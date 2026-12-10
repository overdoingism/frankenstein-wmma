// frank_ref.hpp: a CPU reference of the host API's numerics (frank_wmma.h, docs/HOST.md): the fp8 e4m3 conversions, the scales,
// the kept channels, the fragment layout, hipBLASLt's split of K and its post-split sum, and the GEMM itself on small shapes.
// Everything but the GEMM's sum is exact: the GPU's bytes and floats are reproduced bit for bit (test/hostcheck.cpp).  The GEMM's
// sum is the kernel's f32 accumulation in its own order; here it is taken in double, so a comparison needs a tolerance.
// Header-only C++17, no HIP.  Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace frank_ref {

// every rounding below is spelled out: a volatile store keeps a compiler from fusing a product into a later sum
inline float mul_rn(const float a, const float b) { volatile float r = a * b; return r; }
inline float add_rn(const float a, const float b) { volatile float r = a + b; return r; }
inline float div_rn(const float a, const float b) { volatile float r = a / b; return r; }

inline uint32_t bits(const float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float    from_bits(const uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline float f16_to_f32(const uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return from_bits(s | 0x7f800000u | (m << 13));
    if (e == 0) {   // zero or subnormal: m 2^-24
        const float v = std::ldexp((float) m, -24);
        return s ? -v : v;
    }
    return from_bits(s | ((e + 112) << 23) | (m << 13));
}
inline float bf16_to_f32(const uint16_t b) { return from_bits((uint32_t) b << 16); }

// fp8 e4m3 (OCP): bias 7, no infinities, 0x7f / 0xff NaN, largest 448, subnormals m 2^-9
inline float e4m3_to_f32(const uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 15 && m == 7) v = NAN;
    else if (e == 0) v = std::ldexp((float) m, -9);
    else v = std::ldexp((float) (8 + m), e - 10);
    return s ? -v : v;
}

// f32 to e4m3, round to nearest even on the e4m3 grid (also above 448: a value up to 464 rounds to 448); beyond that, and NaN or
// inf: NaN (0x7f with the sign).  The quantizers never produce such values: their largest product is 448 times (1 + a few ulps).
inline uint8_t f32_to_e4m3(const float v) {
    const uint8_t s = (uint8_t) ((bits(v) >> 31) << 7);
    if (std::isnan(v) || std::isinf(v)) return s | 0x7f;
    const float a = std::fabs(v);
    if (a < std::ldexp(1.0f, -6)) {   // the subnormal grid m 2^-9 (m = 8 is the smallest normal 2^-6 = code 0x08)
        const float n = std::nearbyint(a * 512.0f);   // exact scaling; nearbyint rounds half to even
        return s | (uint8_t) n;
    }
    int e;
    (void) std::frexp(a, &e);   // a = f 2^e, f in [0.5, 1): exponent e - 1, quantum 2^(e - 4)
    const float n = std::nearbyint(std::ldexp(a, 4 - e));   // in [8, 16]
    int ex = e - 1, mant = (int) n - 8;
    if (mant == 8) { ex += 1; mant = 0; }
    const int code = ((ex + 7) << 3) | mant;
    if (code > 0x7e) return s | 0x7f;
    return s | (uint8_t) code;
}

// the smallest 448 * 2^k >= a (a > 0, finite); else a
inline float pow2_amax(const float a) {
    if (!(a > 0.f) || std::isinf(a)) return a;
    int e;
    const float m = std::frexp(a, &e);
    return std::ldexp(448.f, m <= 0.875f ? e - 9 : e - 8);
}

inline int64_t round_up(const int64_t x, const int64_t m) { return (x + m - 1) / m * m; }
inline int64_t k_gemm(const int64_t K, const int keep) { return round_up(K + 2 * (int64_t) keep, 64); }

// the fragment layout (docs/ABI.md): byte offset of (row r, column c) with Kg columns
inline size_t frag_offset(const int64_t r, const int64_t c, const int64_t Kg) {
    const int64_t g = r >> 6, rr = r & 63, b = c >> 6, cc = c & 63;
    const int64_t l = (rr >> 2) + 16 * ((cc >> 4) & 1);
    return (size_t) ((((g * (Kg >> 6) + b) * 8 + 4 * (cc >> 5) + (rr & 3)) * 512) + 16 * l + (cc & 15));
}
// row-major R x Kg -> the fragment layout (rows padded to 64 with zeros), and back
inline std::vector<uint8_t> to_frag(const std::vector<uint8_t> & rm, const int64_t R, const int64_t Kg) {
    std::vector<uint8_t> f((size_t) round_up(R, 64) * Kg, 0);
    for (int64_t r = 0; r < R; ++r) for (int64_t c = 0; c < Kg; ++c) f[frag_offset(r, c, Kg)] = rm[(size_t) (r * Kg + c)];
    return f;
}
inline std::vector<uint8_t> from_frag(const std::vector<uint8_t> & f, const int64_t R, const int64_t Kg) {
    std::vector<uint8_t> rm((size_t) (R * Kg));
    for (int64_t r = 0; r < R; ++r) for (int64_t c = 0; c < Kg; ++c) rm[(size_t) (r * Kg + c)] = f[frag_offset(r, c, Kg)];
    return rm;
}

// ---- the weight: row scales and the fp8 rows (row-major, Kg columns; to_frag gives the GPU's buffer)
// w: M rows of K values (already decoded to float, exactly), row stride ld
inline std::vector<float> weight_scales(const float * w, const int64_t M, const int64_t K, const int64_t ld, const bool pow2) {
    std::vector<float> s((size_t) M);
    for (int64_t m = 0; m < M; ++m) {
        float a = 0.f;
        for (int64_t k = 0; k < K; ++k) a = std::fmax(a, std::fabs(w[m * ld + k]));   // fmax: a NaN is ignored
        if (pow2) a = pow2_amax(a);
        s[(size_t) m] = a > 0.f ? div_rn(a, 448.f) : 1.f;
    }
    return s;
}

// e4m3: w8 holds the weight's own fp8 bytes (w ignored, scale ignored)
inline std::vector<uint8_t> weight_quantize(const float * w, const uint8_t * w8in, const int64_t M, const int64_t K, const int64_t ld,
                                            const float * scale, const int keep, const int32_t * idx) {
    const int64_t Kg = k_gemm(K, keep);
    std::vector<uint8_t> out((size_t) (M * Kg), 0);
    for (int64_t m = 0; m < M; ++m) {
        uint8_t * row = &out[(size_t) (m * Kg)];
        if (w8in != nullptr) {
            for (int64_t k = 0; k < K; ++k) row[k] = w8in[m * ld + k];
            for (int j = 0; j < keep; ++j) { row[K + j] = w8in[m * ld + idx[j]]; row[K + keep + j] = 0; }
            continue;
        }
        const float inv = div_rn(1.f, scale[m]);
        for (int64_t k = 0; k < K; ++k) row[k] = f32_to_e4m3(mul_rn(w[m * ld + k], inv));
        for (int j = 0; j < keep; ++j) {
            const float x = w[m * ld + idx[j]];
            const uint8_t q = f32_to_e4m3(mul_rn(x, inv));
            row[K + j]        = q;
            row[K + keep + j] = f32_to_e4m3(std::fma(x, inv, -e4m3_to_f32(q)));
        }
    }
    return out;
}

// ---- the activations: the batch scale, the kept channels and the fp8 rows (row-major, Kg columns)
struct act_result {
    std::vector<uint8_t> x8;    // T rows of Kg
    float sx = 1.f;             // the scale of x8
    float amax = 0.f;           // the amax the scale was taken from (after pow2)
    std::vector<int32_t> idx;   // the kept channels, largest first
};
inline act_result act_quantize(const float * x, const int64_t T, const int64_t K, const int64_t ld, const int keep, const bool pow2) {
    act_result r;
    float a = 0.f;
    if (keep > 0) {
        std::vector<float> ca((size_t) K, 0.f);
        for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) ca[(size_t) k] = std::fmax(ca[(size_t) k], std::fabs(x[t * ld + k]));
        std::vector<uint64_t> key((size_t) K);
        for (int64_t k = 0; k < K; ++k) key[(size_t) k] = ((uint64_t) bits(ca[(size_t) k]) << 32) | (uint64_t) (0xffffffffu - (uint32_t) k);
        std::partial_sort(key.begin(), key.begin() + keep, key.end(), [](uint64_t p, uint64_t q) { return p > q; });
        for (int j = 0; j < keep; ++j) r.idx.push_back((int32_t) (0xffffffffu - (uint32_t) (key[(size_t) j] & 0xffffffffu)));
        a = from_bits((uint32_t) (key[0] >> 32));
    } else {
        for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) a = std::fmax(a, std::fabs(x[t * ld + k]));
    }
    if (pow2) a = pow2_amax(a);
    r.amax = a;
    const float inv = a > 0.f ? div_rn(448.f, a) : 0.f;
    r.sx = a > 0.f ? div_rn(a, 448.f) : 1.f;
    const int64_t Kg = k_gemm(K, keep);
    r.x8.assign((size_t) (T * Kg), 0);
    for (int64_t t = 0; t < T; ++t) {
        uint8_t * row = &r.x8[(size_t) (t * Kg)];
        for (int64_t k = 0; k < K; ++k) row[k] = f32_to_e4m3(mul_rn(x[t * ld + k], inv));
        for (int j = 0; j < keep; ++j) {
            const float v = x[t * ld + r.idx[(size_t) j]];
            const uint8_t q = f32_to_e4m3(mul_rn(v, inv));
            row[K + j]        = f32_to_e4m3(std::fma(v, inv, -e4m3_to_f32(q)));
            row[K + keep + j] = q;
        }
    }
    return r;
}

// ---- hipBLASLt's split of K
inline int splits_auto(const int64_t M, const int64_t T, const int64_t Kg, const int cus) {
    const int64_t wgs = ((M + 127) / 128) * ((T + 127) / 128);
    return (int) std::min<int64_t>(std::max<int64_t>(1, Kg / 64 / 3), std::max<int64_t>(1, cus / wgs));
}
// the 64-column K blocks of slice g of n (interleaved: g, g + n, g + 2n, ...)
inline std::vector<int64_t> split_blocks(const int64_t Kg, const int n, const int g) {
    std::vector<int64_t> b;
    for (int64_t i = g; i < Kg / 64; i += n) b.push_back(i);
    return b;
}
// the post-split sum: part = n slices of T x M floats
inline void split_sum(const float * part, const int n, const int64_t M, const int64_t T, const float * alpha, const float sx,
                      const float * c, float * y) {
    const int64_t e = M * T;
    for (int64_t i = 0; i < e; ++i) {
        float acc = 0.f;
        for (int g = 0; g < n; ++g) acc = add_rn(acc, part[(size_t) (g * e + i)]);
        acc = mul_rn(acc, sx);
        acc = mul_rn(acc, alpha[(size_t) (i % M)]);
        if (c != nullptr) acc = add_rn(acc, c[(size_t) i]);
        y[(size_t) i] = acc;
    }
}

// ---- the GEMM of one output element: the exact sum (double; the products of two e4m3 values are exact in it, and so is their
// sum unless it spans more than ~2^29 times the smallest product), its magnitude bound sum |products|, and the kernel's chain
// after the sum: ((sum * sx) * alpha) (+ c) + 0
struct dot_result { double sum = 0, mag = 0; };
inline dot_result dot(const uint8_t * w8row, const uint8_t * x8row, const int64_t Kg) {
    dot_result d;
    for (int64_t k = 0; k < Kg; ++k) {
        const double p = (double) e4m3_to_f32(w8row[k]) * (double) e4m3_to_f32(x8row[k]);
        d.sum += p; d.mag += std::fabs(p);
    }
    return d;
}
inline float finish(const float sum, const float sx, const float alpha, const float * c) {
    float v = mul_rn(mul_rn(sum, sx), alpha);
    if (c != nullptr) v = add_rn(v, *c);
    return add_rn(v, 0.f);
}

}   // namespace frank_ref
