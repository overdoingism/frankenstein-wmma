// refcheck: the CPU reference (host/frank_ref.hpp) checked against independent brute-force versions, no GPU:
//   - f32 -> e4m3: every code round-trips; 2 million values against the nearest grid point by search (ties to the even code,
//     above 464 NaN, the sign kept on zero)
//   - e4m3 -> f32 and f16 -> f32 against the compiler's own conversions
//   - the power-of-two amax: the smallest 448 * 2^k not below the amax
//   - the fragment layout: a bijection onto the padded buffer, equal to test/extcheck.cpp's to_frag, and the chunk -> (row, column)
//     map of the quantization kernel (host/frank_wmma.cpp, k_quant_frag) lands every byte where frag_offset puts it
//   - hipBLASLt's slices of K: block counts as test/gsucheck.cpp (the first nb % n slices one more)
//   - the kept channels: largest channel amax first, ties to the lower channel; the residual columns
//   - the quantization kernel's own per-chunk code (host/frank_wmma_quant.inc) run on the CPU with the reference's conversions:
//     every byte of the activation and weight buffers (f32 / f16 / bf16 / e4m3, K tails, kept channels, row strides, padding)
//     equals the reference's
// usage: refcheck.  Exit 0: PASS.  build: c++ -O2 -std=c++17 -Ihost test/refcheck.cpp -o build/refcheck
// Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
#include "frank_ref.hpp"

#include <math.h>
#include <type_traits>
#include "frank_wmma_quant.inc"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace frank_ref;

// the conversions of host/frank_wmma_quant.inc on the CPU (the GPU's: RDNA4's fp8 instructions)
struct host_cv {
    static float to_f32(const float x) { return x; }
    static float to_f32(const frank_q::f16_t x) { return f16_to_f32(x.v); }
    static float to_f32(const frank_q::bf16_t x) { return bf16_to_f32(x.v); }
    template <typename S> static void load16(const S * p, float v[16]) { for (int i = 0; i < 16; ++i) v[i] = to_f32(p[i]); }
    static void load16_bytes(const uint8_t * p, uint32_t w[4]) { for (int i = 0; i < 16; ++i) w[i >> 2] |= (uint32_t) p[i] << (8 * (i & 3)); }
    static uint32_t cvt4(const float a, const float b, const float c, const float d) {
        return f32_to_e4m3(a) | (uint32_t) f32_to_e4m3(b) << 8 | (uint32_t) f32_to_e4m3(c) << 16 | (uint32_t) f32_to_e4m3(d) << 24;
    }
    static uint32_t cvt1(const float a) { return f32_to_e4m3(a); }
    static float dec1(const uint32_t b) { return e4m3_to_f32((uint8_t) b); }
};

// every chunk of a fragment-layout buffer through frank_q::quant_chunk
template <typename S, bool ACT>
static std::vector<uint8_t> run_chunks(const S * src, const int64_t R, const int64_t K, const int64_t ld, const int keep, const int32_t * idx,
                                       const float * scale, const float inv_batch) {
    const int64_t Kg = k_gemm(K, keep), n = round_up(R, 64) * Kg / 16;
    std::vector<uint8_t> out((size_t) (n * 16));
    for (int64_t q = 0; q < n; ++q) {
        uint32_t w[4];
        frank_q::quant_chunk<S, ACT, host_cv>(src, R, K, ld, Kg, keep, idx, scale, inv_batch, q, w);
        memcpy(&out[(size_t) (q * 16)], w, 16);
    }
    return out;
}

static int g_fail = 0;
static void result(const char * what, const long bad, const long n) {
    printf("%-60s %s (%ld of %ld)\n", what, bad == 0 ? "PASS" : "FAIL", bad, n);
    g_fail += bad != 0;
}

// the nearest e4m3 code by search: the finite codes' values, ties to the even code; NaN above 464 (the midpoint to 480)
static uint8_t e4m3_search(const float v) {
    const uint8_t s = (uint8_t) ((bits(v) >> 31) << 7);
    const double a = std::fabs((double) v);
    if (a > 464.0) return s | 0x7f;
    int best = 0; double bd = 1e300;
    for (int c = 0; c <= 0x7e; ++c) {
        const double d = std::fabs((double) e4m3_to_f32((uint8_t) c) - a);
        if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
    }
    return s | (uint8_t) best;
}

int main() {
    std::mt19937 rng(7);
    // e4m3 round trip
    {
        long bad = 0, n = 0;
        for (int b = 0; b < 256; ++b) {
            if ((b & 0x7f) == 0x7f) continue;
            ++n; bad += f32_to_e4m3(e4m3_to_f32((uint8_t) b)) != b;
        }
        result("e4m3: every finite code round-trips", bad, n);
    }
    // f32 -> e4m3 against the search: magnitudes 2^-14 .. 2^9.2 (log-uniform), the grid's midpoints, and around 448
    {
        long bad = 0, n = 0;
        std::uniform_real_distribution<float> le(-14.f, 9.2f);
        std::vector<float> vs;
        for (int i = 0; i < 2000000; ++i) vs.push_back((rng() & 1 ? -1.f : 1.f) * std::exp2(le(rng)));
        for (int c = 0; c < 0x7e; ++c) {   // exact midpoints between neighbouring codes, and one ulp either side
            const float m = (float) (((double) e4m3_to_f32((uint8_t) c) + (double) e4m3_to_f32((uint8_t) (c + 1))) / 2);
            for (float x : { m, std::nextafter(m, 0.f), std::nextafter(m, 1e9f) }) { vs.push_back(x); vs.push_back(-x); }
        }
        for (float x : { 448.f, 448.00003f, 460.f, 464.f, std::nextafter(464.f, 1e9f), 479.f, 480.f, 1e6f, 0.f, -0.f, 1e-30f, -1e-30f,
                         std::ldexp(1.f, -10), std::ldexp(3.f, -11), std::ldexp(1.f, -126), -std::ldexp(1.f, -149) }) vs.push_back(x);
        for (float x : vs) { ++n; bad += f32_to_e4m3(x) != e4m3_search(x); }
        result("e4m3: f32 -> e4m3 = nearest grid point (search)", bad, n);
        // values a few ulps above 448 (the quantizers' largest products) must give 448
        long b2 = 0;
        float x = 448.f;
        for (int i = 0; i < 64; ++i, x = std::nextafter(x, 1e9f)) b2 += f32_to_e4m3(x) != 0x7e;
        result("e4m3: 448 .. 448 + 64 ulps -> 448", b2, 64);
    }
    // e4m3 -> f32 values (by the format's definition), f16 -> f32 against _Float16
    {
        long bad = 0;
        const double expect[] = { 0, 0.001953125, 0.015625, 0.017578125, 1.0, 1.125, 240, 256, 448 };
        const uint8_t codes[] = { 0x00, 0x01, 0x08, 0x09, 0x38, 0x39, 0x77, 0x78, 0x7e };
        for (int i = 0; i < 9; ++i) bad += (double) e4m3_to_f32(codes[i]) != expect[i] || (double) e4m3_to_f32(codes[i] | 0x80) != -expect[i];
        bad += !std::isnan(e4m3_to_f32(0x7f)) || !std::isnan(e4m3_to_f32(0xff));
        result("e4m3 -> f32: known codes", bad, 19);
        long b2 = 0;
        for (uint32_t h = 0; h < 65536; ++h) {
            _Float16 hf; const uint16_t hb = (uint16_t) h; memcpy(&hf, &hb, 2);
            const float a = (float) hf, b = f16_to_f32(hb);
            b2 += std::isnan(a) ? !std::isnan(b) : bits(a) != bits(b);
        }
        result("f16 -> f32: all 65536 codes = _Float16", b2, 65536);
    }
    // the power-of-two amax
    {
        long bad = 0, n = 0;
        std::uniform_real_distribution<float> le(-30.f, 30.f);
        for (int i = 0; i < 200000; ++i) {
            const float a = std::exp2(le(rng)), r = pow2_amax(a);
            int e; const float m = std::frexp(r / 448.f, &e);
            ++n; bad += !(r >= a && m == 0.5f && r / 2 < a);
        }
        for (float a : { 448.f, 224.f, 896.f, 1.f, 0.875f }) { ++n; bad += pow2_amax(a) != (a == 1.f ? 1.75f : a); }
        ++n; bad += pow2_amax(0.f) != 0.f;
        result("pow2: smallest 448 * 2^k >= amax", bad, n);
    }
    // the fragment layout
    {
        long bad = 0, n = 0;
        for (int64_t R : { 1, 20, 64, 65, 260 }) for (int64_t Kg : { 64, 128, 2176 }) {
            const int64_t Rp = round_up(R, 64);
            std::vector<uint8_t> seen((size_t) (Rp * Kg), 0);
            for (int64_t r = 0; r < Rp; ++r) for (int64_t c = 0; c < Kg; ++c) {
                const size_t o = frag_offset(r, c, Kg);
                ++n; bad += o >= seen.size() || seen[o]++;
                // test/extcheck.cpp's to_frag: piece 4 h + j, lane l: row 64 g + 4 (l % 16) + j, column 64 b + 32 h + 16 (l / 16)
                const int64_t g = r / 64, b = c / 64, j = r % 4, h = (c % 64) / 32, l = (r % 64) / 4 + 16 * ((c % 32) / 16);
                bad += o != (size_t) (((g * (Kg / 64) + b) * 8 + 4 * h + j) * 512 + 16 * l + (c % 16));
            }
            // the quantization kernel's chunk map (host/frank_wmma.cpp, k_quant_frag)
            const int64_t KB = Kg >> 6, nch = Rp * Kg / 16;
            for (int64_t q = 0; q < nch; ++q) {
                const int ll = (int) (q & 31), p = (int) ((q >> 5) & 7);
                const int64_t gb = q >> 8, gg = gb / KB, bb = gb - gg * KB;
                const int64_t r = 64 * gg + 4 * (ll & 15) + (p & 3);
                const int64_t c0 = 64 * bb + 32 * (p >> 2) + 16 * (ll >> 4);
                for (int i = 0; i < 16; ++i) { ++n; bad += frag_offset(r, c0 + i, Kg) != (size_t) (q * 16 + i); }
            }
        }
        result("fragment layout: bijection, = extcheck's, = the kernel's chunk map", bad, n);
    }
    // hipBLASLt's slices of K
    {
        long bad = 0, n = 0;
        for (int64_t nb : { 3, 4, 34, 82, 98 }) for (int s = 1; s <= 11 && s <= nb; ++s) {
            std::vector<int> cover((size_t) nb, 0);
            for (int g = 0; g < s; ++g) {
                const std::vector<int64_t> blk = split_blocks(64 * nb, s, g);
                ++n; bad += (int64_t) blk.size() != nb / s + (g < nb % s ? 1 : 0);
                for (size_t i = 0; i < blk.size(); ++i) { cover[(size_t) blk[i]]++; ++n; bad += blk[i] != g + (int64_t) i * s; }
            }
            for (int c : cover) { ++n; bad += c != 1; }
        }
        result("split: slice g takes blocks g, g + n, ...; first nb % n one more", bad, n);
    }
    // the kept channels and the residual columns
    {
        long bad = 0, n = 0;
        const int64_t T = 3, K = 10;
        // channel amax: 5 4 4 9 0 4 1 9 2 3 (ties: 3 / 7 at 9, 1 / 2 / 5 at 4)
        const float amax[K] = { 5, 4, 4, 9, 0, 4, 1, 9, 2, 3 };
        std::vector<float> x((size_t) (T * K));
        for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) x[(size_t) (t * K + k)] = (t == 1 ? -1.f : 0.5f) * amax[k];
        const act_result a = act_quantize(x.data(), T, K, K, 5, false);
        const int32_t want[5] = { 3, 7, 0, 1, 2 };
        for (int j = 0; j < 5; ++j) { ++n; bad += a.idx[(size_t) j] != want[j]; }
        ++n; bad += a.amax != 9.f || bits(a.sx) != bits(div_rn(9.f, 448.f));
        const int64_t Kg = k_gemm(K, 5);
        for (int64_t t = 0; t < T; ++t) for (int j = 0; j < 5; ++j) {
            const float v = x[(size_t) (t * K + want[j])], inv = div_rn(448.f, 9.f);
            const uint8_t q = a.x8[(size_t) (t * Kg + K + 5 + j)], r = a.x8[(size_t) (t * Kg + K + j)];
            ++n; bad += q != a.x8[(size_t) (t * Kg + want[j])];                       // the value again
            ++n; bad += r != f32_to_e4m3(std::fma(v, inv, -e4m3_to_f32(q)));         // its residual
        }
        for (int64_t t = 0; t < T; ++t) for (int64_t c = K + 10; c < Kg; ++c) { ++n; bad += a.x8[(size_t) (t * Kg + c)] != 0; }
        result("keep: order, ties to the lower channel, residual columns", bad, n);
    }
    // the kernel's chunk code against the reference
    {
        long bad = 0, n = 0;
        struct shape { int64_t R, K; int keep, pad; bool pow2; int type; };   // type: 0 f32, 1 f16, 2 bf16, 3 e4m3 (weights)
        const shape shapes[] = { { 20, 2048, 64, 0, true, 1 }, { 24, 100, 0, 0, false, 0 }, { 63, 1000, 8, 3, true, 2 }, { 1, 64, 0, 0, false, 0 },
                                 { 65, 192, 3, 5, false, 1 }, { 130, 640, 248, 0, true, 3 }, { 260, 1024, 64, 0, true, 0 }, { 4, 17, 17, 2, true, 2 } };
        std::normal_distribution<float> nd(0.f, 1.f);
        for (const shape & sh : shapes) {
            const int64_t R = sh.R, K = sh.K, ld = K + sh.pad, Kg = k_gemm(K, sh.keep);
            std::vector<float> f((size_t) (R * ld), 0.f);
            std::vector<uint16_t> h((size_t) (R * ld), 0);
            std::vector<uint8_t> e((size_t) (R * ld), 0);
            for (int64_t r = 0; r < R; ++r) for (int64_t k = 0; k < K; ++k) {
                const size_t i = (size_t) (r * ld + k);
                const float v = nd(rng) * (k % 37 == 5 ? 40.f : 1.f) * (r == 0 ? 0.f : 1.f);
                if (sh.type == 1) { const _Float16 x = (_Float16) v; memcpy(&h[i], &x, 2); f[i] = f16_to_f32(h[i]); }
                else if (sh.type == 2) { h[i] = (uint16_t) (bits(v) >> 16); f[i] = bf16_to_f32(h[i]); }
                else if (sh.type == 3) { e[i] = f32_to_e4m3(v * 50.f); f[i] = e4m3_to_f32(e[i]); }
                else f[i] = v;
            }
            // activations (not e4m3): the reference's amax, kept channels and bytes
            std::vector<int32_t> idx;
            if (sh.type != 3) {
                const act_result a = act_quantize(f.data(), R, K, ld, sh.keep, sh.pow2);
                idx = a.idx;
                const float inv = a.amax > 0.f ? div_rn(448.f, a.amax) : 0.f;
                std::vector<uint8_t> g;
                if (sh.type == 0) g = run_chunks<float, true>(f.data(), R, K, ld, sh.keep, idx.data(), nullptr, inv);
                else if (sh.type == 1) g = run_chunks<frank_q::f16_t, true>((const frank_q::f16_t *) h.data(), R, K, ld, sh.keep, idx.data(), nullptr, inv);
                else g = run_chunks<frank_q::bf16_t, true>((const frank_q::bf16_t *) h.data(), R, K, ld, sh.keep, idx.data(), nullptr, inv);
                const std::vector<uint8_t> r = to_frag(a.x8, R, Kg);
                for (size_t i = 0; i < r.size(); ++i) { ++n; bad += g[i] != r[i]; }
            } else {
                for (int j = 0; j < sh.keep; ++j) idx.push_back((int32_t) ((j * 7 + 3) % K));
            }
            // weights: row scales, bytes
            const std::vector<float> sc = weight_scales(f.data(), R, K, ld, sh.pow2);
            const std::vector<uint8_t> rw = to_frag(weight_quantize(f.data(), sh.type == 3 ? e.data() : nullptr, R, K, ld, sc.data(), sh.keep, idx.data()), R, Kg);
            std::vector<uint8_t> gw;
            if (sh.type == 0) gw = run_chunks<float, false>(f.data(), R, K, ld, sh.keep, idx.data(), sc.data(), 0.f);
            else if (sh.type == 1) gw = run_chunks<frank_q::f16_t, false>((const frank_q::f16_t *) h.data(), R, K, ld, sh.keep, idx.data(), sc.data(), 0.f);
            else if (sh.type == 2) gw = run_chunks<frank_q::bf16_t, false>((const frank_q::bf16_t *) h.data(), R, K, ld, sh.keep, idx.data(), sc.data(), 0.f);
            else gw = run_chunks<frank_q::e4m3_t, false>((const frank_q::e4m3_t *) e.data(), R, K, ld, sh.keep, idx.data(), nullptr, 0.f);
            for (size_t i = 0; i < rw.size(); ++i) { ++n; bad += gw[i] != rw[i]; }
        }
        result("the kernel's chunk code (CPU run) = the reference, every byte", bad, n);
    }
    printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
