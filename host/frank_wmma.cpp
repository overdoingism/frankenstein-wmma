// frank_wmma.cpp: the host API of frank_wmma.h -- its device kernels (quantization to fp8 e4m3 straight into the fragment
// layout, the top-k of the kept channels, the post-split sum) and the launches of the GEMM code objects (frank_v2.co,
// frank_v2_gsu.co) through the HIP module API.  docs/HOST.md.
//
// Build: hipcc (or clang -x hip) for gfx1201, e.g. hipcc -O3 -std=c++17 --offload-arch=gfx1201 -c frank_wmma.cpp.  The kernels use
// RDNA4's fp8 conversion instructions (other targets compile to a trap).  Do not build with -ffast-math or
// -fno-hip-fp32-correctly-rounded-divide-sqrt: the scales are correctly rounded f32 divisions.
// Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
#include "frank_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <type_traits>

// every operation below is rounded on its own: no fused multiply-add the source does not spell out (docs/HOST.md, "Numerics")
#pragma clang fp contract(off)

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define FRANK_RDNA4 1
#endif

#define FRANK_HD __host__ __device__
#include "frank_wmma_quant.inc"

namespace {

constexpr int64_t round_up(const int64_t x, const int64_t m) { return (x + m - 1) / m * m; }

// limits of the kernels' 32-bit arguments and offsets (docs/HOST.md, "Limits")
constexpr int64_t MAX_M  = (int64_t) 1 << 22;   // 128 tokens x M floats of a tile column stay below 2^31 bytes
constexpr int64_t MAX_T  = ((int64_t) 1 << 31) - 1;
constexpr int64_t MAX_KG = (int64_t) 1 << 24;

// ---- element types
using frank_q::f16_t;
using frank_q::bf16_t;
using frank_q::e4m3_t;

__device__ __forceinline__ float to_f32(const float x)  { return x; }
__device__ __forceinline__ float to_f32(const f16_t x)  { return (float) __builtin_bit_cast(_Float16, x.v); }
__device__ __forceinline__ float to_f32(const bf16_t x) { return __uint_as_float((uint32_t) x.v << 16); }

// the smallest 448 * 2^k >= a (a > 0, finite): a = m 2^e, m in [0.5, 1), 448 = 0.875 * 2^9; no rounding involved
__device__ __forceinline__ float pow2_amax(const float a) {
    if (!(a > 0.f) || isinf(a)) return a;
    int e;
    const float m = frexpf(a, &e);
    return ldexpf(448.f, m <= 0.875f ? e - 9 : e - 8);
}

// max over a block of 256 threads (wave32); the result in thread 0.  A maximum does not depend on the order.
__device__ float block_max256(float a) {
    __shared__ float red[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    }
    __syncthreads();   // red may be reused
    return a;
}

// ---- weights: row scales
template <typename S>
__global__ void __launch_bounds__(256) k_row_scale(const S * __restrict__ w, const int64_t M, const int64_t K, const int64_t ld,
                                                   const unsigned flags, float * __restrict__ scale) {
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
        const S * row = w + r * ld;
        float a = 0.f;
        for (int64_t k = threadIdx.x; k < K; k += 256) a = fmaxf(a, fabsf(to_f32(row[k])));
        a = block_max256(a);
        if (threadIdx.x == 0) {
            if (flags & FRANK_POW2) a = pow2_amax(a);
            scale[r] = a > 0.f ? a / 448.f : 1.f;
        }
    }
}

// ---- activations: the batch amax (no kept channels) and the channel amax (kept channels), as float bits (atomic max: for
// non-negative floats the bit patterns order like the values)
template <typename S>
__global__ void __launch_bounds__(256) k_batch_amax(const S * __restrict__ x, const int64_t T, const int64_t K, const int64_t ld,
                                                    unsigned * __restrict__ bits) {
    float a = 0.f;
    for (int64_t r = blockIdx.x; r < T; r += gridDim.x) {
        const S * row = x + r * ld;
        for (int64_t k = threadIdx.x; k < K; k += 256) a = fmaxf(a, fabsf(to_f32(row[k])));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
    if ((threadIdx.x & 31) == 0) atomicMax(bits, __float_as_uint(a));
}

// one thread per channel and block of 64 rows
template <typename S>
__global__ void __launch_bounds__(256) k_chan_amax(const S * __restrict__ x, const int64_t T, const int64_t K, const int64_t ld,
                                                   unsigned * __restrict__ cbits) {
    const int64_t k = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (k >= K) return;
    for (int64_t t0 = (int64_t) blockIdx.y * 64; t0 < T; t0 += (int64_t) gridDim.y * 64) {
        const int64_t t1 = t0 + 64 < T ? t0 + 64 : T;
        float a = 0.f;
        for (int64_t t = t0; t < t1; ++t) a = fmaxf(a, fabsf(to_f32(x[t * ld + k])));
        atomicMax(cbits + k, __float_as_uint(a));
    }
}

// ---- the kept channels: the keep largest channel amaxes, ordered by amax (ties to the lower channel).  Keys (amax bits << 32 |
// ~channel) are distinct, so any correct sort gives the same list.  Stage 1: G blocks each keep the top keep of their segment of
// the channels; stage 2: one block merges the G * keep candidates and writes the channels and the batch amax (the largest
// channel amax = the largest |x| of the batch).
__device__ void bitonic_desc(unsigned long long * key, const int n) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
                const int lo = 2 * i - (i & (stride - 1)), hi = lo + stride;
                const bool desc = (lo & size) == 0;
                const unsigned long long a = key[lo], b = key[hi];
                if ((a < b) == desc) { key[lo] = b; key[hi] = a; }
            }
            __syncthreads();
        }
    }
}

__global__ void k_topk_part(const unsigned * __restrict__ cbits, const int64_t K, const int seg, const int P, const int k,
                            unsigned long long * __restrict__ cand) {
    extern __shared__ unsigned long long key[];
    const int64_t c0 = (int64_t) blockIdx.x * seg;
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int64_t c = c0 + i;
        key[i] = (i < seg && c < K) ? ((unsigned long long) cbits[c] << 32) | (0xffffffffu - (unsigned) c) : 0ull;
    }
    __syncthreads();
    bitonic_desc(key, P);
    for (int j = threadIdx.x; j < k; j += blockDim.x) cand[(size_t) blockIdx.x * k + j] = j < P ? key[j] : 0ull;
}

// all G * k candidates sorted at once (P >= G * k, a power of two)
__global__ void k_topk_merge_sort(const unsigned long long * __restrict__ cand, const int n, const int P, const int k,
                                  int32_t * __restrict__ idx, unsigned * __restrict__ bits) {
    extern __shared__ unsigned long long key[];
    for (int i = threadIdx.x; i < P; i += blockDim.x) key[i] = i < n ? cand[i] : 0ull;
    __syncthreads();
    bitonic_desc(key, P);
    for (int j = threadIdx.x; j < k; j += blockDim.x) idx[j] = (int32_t) (0xffffffffu - (unsigned) (key[j] & 0xffffffffu));
    if (threadIdx.x == 0) *bits = (unsigned) (key[0] >> 32);
}

// the G lists (each its segment's top k, sorted descending) merged pairwise into their top Pk (Pk = k rounded up to a power of
// two, zero padded): z[i] = max(x[i], y[Pk - 1 - i]) keeps the top Pk of both as a bitonic sequence, which log2(Pk) half-cleaner
// steps sort; log2(Gp) such levels leave the top k of all G * k candidates in order
__global__ void k_topk_merge(const unsigned long long * __restrict__ cand, const int G, const int k, const int Gp, const int Pk,
                             int32_t * __restrict__ idx, unsigned * __restrict__ bits) {
    extern __shared__ unsigned long long key[];   // Gp lists of Pk
    for (int i = threadIdx.x; i < Gp * Pk; i += blockDim.x) {
        const int l = i / Pk, j = i - l * Pk;
        key[i] = l < G && j < k ? cand[(size_t) l * k + j] : 0ull;
    }
    __syncthreads();
    for (int s = 1; s < Gp; s <<= 1) {
        const int nm = Gp / (2 * s);
        for (int t = threadIdx.x; t < nm * Pk; t += blockDim.x) {
            const int m = t / Pk, i = t - m * Pk;
            unsigned long long * x = key + (size_t) (2 * s * m) * Pk;
            const unsigned long long b = x[(size_t) s * Pk + Pk - 1 - i];
            if (b > x[i]) x[i] = b;
        }
        __syncthreads();
        for (int st = Pk / 2; st > 0; st >>= 1) {
            for (int t = threadIdx.x; t < nm * (Pk / 2); t += blockDim.x) {
                const int m = t / (Pk / 2), i = t - m * (Pk / 2);
                unsigned long long * x = key + (size_t) (2 * s * m) * Pk;
                const int lo = 2 * i - (i & (st - 1)), hi = lo + st;
                const unsigned long long a = x[lo], b = x[hi];
                if (a < b) { x[lo] = b; x[hi] = a; }
            }
            __syncthreads();
        }
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) idx[j] = (int32_t) (0xffffffffu - (unsigned) (key[j] & 0xffffffffu));
    if (threadIdx.x == 0) *bits = (unsigned) (key[0] >> 32);
}

int pow2_ceil(const int n) { int p = 1; while (p < n) p <<= 1; return p; }

// the top-k's geometry: G stage-1 blocks of seg channels (G * keep <= 4096 candidates), padded sizes; false: K too large
struct topk_geom {
    int G = 1, seg = 0, P1 = 0, Gp = 1, Pk = 1, P2 = 0;
    bool merge = true, ok = false;
    topk_geom(const int64_t K, const int keep) {
        if (keep <= 0) return;
        G   = std::max(1, std::min(64, 4096 / keep));
        const int64_t s = (K + G - 1) / G;
        if (s > 4096) return;
        seg = (int) s;
        P1  = pow2_ceil(std::max(seg, keep));
        Gp  = pow2_ceil(G);
        Pk  = pow2_ceil(keep);
        P2  = pow2_ceil(G * keep);
        merge = Gp * Pk <= 4096;
        ok  = P1 <= 4096 && (merge || P2 <= 4096);
    }
};

// workspace of frank_act_quantize: [ batch amax bits (256 B) | channel amax K u32 | top-k candidates G * keep u64 ]
struct act_ws {
    size_t o_cb = 256, o_cand = 0, need = 256;
    act_ws(const int64_t K, const int keep) {
        if (keep <= 0) return;
        const topk_geom tg(K, keep);
        o_cand = o_cb + round_up(K * 4, 256);
        need   = o_cand + (size_t) tg.G * keep * 8;
    }
};

// ---- quantization into the fragment layout: one thread per 16-byte chunk of the output (rows R rounded up to 64, Kg columns),
// the chunk's code in frank_wmma_quant.inc; consecutive threads write consecutive 16 bytes.  ACT: the activations (one scale for
// the batch: inv from the amax bits, the scale itself to sx), else a weight (inv = 1 / its row scale).
template <typename S>
__device__ __forceinline__ void load16(const S * p, float v[16]) {
    if constexpr (std::is_same<S, float>::value) {
        if (((uintptr_t) p & 15) == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f = ((const float4 *) p)[i];
                v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
            }
            return;
        }
    } else {
        if (((uintptr_t) p & 15) == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 u = ((const uint4 *) p)[i];
                const uint32_t e[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[8 * i + 2 * j]     = to_f32(S{ (uint16_t) (e[j] & 0xffffu) });
                    v[8 * i + 2 * j + 1] = to_f32(S{ (uint16_t) (e[j] >> 16) });
                }
            }
            return;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = to_f32(p[i]);
}

#if defined(FRANK_RDNA4)
// the conversions on the GPU: RDNA4's fp8 e4m3 (OCP) instructions, round to nearest even
struct dev_cv {
    static __device__ __forceinline__ float to_f32(const float x)  { return x; }
    static __device__ __forceinline__ float to_f32(const f16_t x)  { return ::to_f32(x); }
    static __device__ __forceinline__ float to_f32(const bf16_t x) { return ::to_f32(x); }
    template <typename S> static __device__ __forceinline__ void load16(const S * p, float v[16]) { ::load16(p, v); }
    static __device__ __forceinline__ void load16_bytes(const uint8_t * p, uint32_t w[4]) {
        if (((uintptr_t) p & 15) == 0) {
            const uint4 u = *(const uint4 *) p;
            w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w;
            return;
        }
        for (int i = 0; i < 16; ++i) w[i >> 2] |= (uint32_t) p[i] << (8 * (i & 3));
    }
    static __device__ __forceinline__ uint32_t cvt4(const float a, const float b, const float c, const float d) {
        int w = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
        w     = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, w, true);
        return (uint32_t) w;
    }
    static __device__ __forceinline__ uint32_t cvt1(const float a) { return (uint32_t) __builtin_amdgcn_cvt_pk_fp8_f32(a, 0.f, 0, false) & 0xffu; }
    static __device__ __forceinline__ float    dec1(const uint32_t b) { return __builtin_amdgcn_cvt_f32_fp8((int) b, 0); }
};
#endif

template <typename S, bool ACT>
__global__ void __launch_bounds__(256) k_quant_frag(const S * __restrict__ src, const int64_t R, const int64_t K, const int64_t ld,
        const int64_t Kg, const int keep, const int32_t * __restrict__ idx, const float * __restrict__ row_scale,
        const unsigned * __restrict__ amax_bits, const unsigned flags, uint8_t * __restrict__ out, float * __restrict__ sx,
        const int64_t nchunks) {
#if defined(FRANK_RDNA4)
    float inv_batch = 0.f;
    if constexpr (ACT) {
        float a = __uint_as_float(*amax_bits);
        if (flags & FRANK_POW2) a = pow2_amax(a);
        inv_batch = a > 0.f ? 448.f / a : 0.f;
        if (blockIdx.x == 0 && threadIdx.x == 0) *sx = a > 0.f ? a / 448.f : 1.f;
    }
    for (int64_t q = (int64_t) blockIdx.x * 256 + threadIdx.x; q < nchunks; q += (int64_t) gridDim.x * 256) {
        uint32_t w[4];
        frank_q::quant_chunk<S, ACT, dev_cv>(src, R, K, ld, Kg, keep, idx, row_scale, inv_batch, q, w);
        *(uint4 *) (out + q * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
#else
    (void) src; (void) R; (void) K; (void) ld; (void) Kg; (void) keep; (void) idx; (void) row_scale; (void) amax_bits; (void) flags;
    (void) out; (void) sx; (void) nchunks;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ---- the post-split sum (hipBLASLt's conversion kernel for its multiple-buffer split): acc = 0; acc += the slices' sums in
// order; acc *= sx; acc *= alpha[m]; acc += c -- each step rounded on its own (contraction is off in this file)
__global__ void __launch_bounds__(256) k_split_sum(const float * __restrict__ part, const int splits, const int64_t n, const int64_t M,
        const float * __restrict__ alpha, const float * __restrict__ sx, const float * c, float * y) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) {
        float acc = 0.0f;
        for (int g = 0; g < splits; ++g) acc = acc + part[g * n + i];
        acc = acc * *sx;
        acc = acc * alpha[i % M];
        if (c != nullptr) acc = acc + c[i];
        y[i] = acc;
    }
}

unsigned grid_for(const int64_t items, const int64_t per_block, const int64_t cap) {
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>((items + per_block - 1) / per_block, cap));
}

// the GEMM kernels' arguments (docs/ABI.md): 64 bytes; the split-K kernel adds the slice count (72 bytes)
struct gemm_args {
    float * d; const float * c; const uint8_t * a; const uint8_t * b; const float * alpha_vec; const float * scale_b;
    uint32_t m, n, k; float beta;
};
static_assert(sizeof(gemm_args) == 64, "the kernels' argument layout is 64 bytes");
struct split_args { gemm_args x; uint32_t splits, pad; };
static_assert(sizeof(split_args) == 72, "the split-K kernel's arguments are 72 bytes");

hipError_t launch_co(hipFunction_t fn, void * args, size_t size, const unsigned grid, hipStream_t stream) {
    void * cfg[] = { HIP_LAUNCH_PARAM_BUFFER_POINTER, args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END };
    return hipModuleLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, stream, nullptr, cfg);
}

bool type_ok(const frank_type t, const bool e4m3_ok) {
    return t == FRANK_TYPE_F32 || t == FRANK_TYPE_F16 || t == FRANK_TYPE_BF16 || (e4m3_ok && t == FRANK_TYPE_E4M3);
}

template <typename S>
hipError_t act_quantize(const S * x, const int64_t T, const int64_t K, const int64_t ldx, const int keep, const unsigned flags,
                               char * ws, uint8_t * xq, float * sx, int32_t * idx, hipStream_t stream) {
    const act_ws L(K, keep);
    unsigned * bits = (unsigned *) ws;
    hipError_t e;
    if (keep == 0) {
        if ((e = hipMemsetAsync(bits, 0, 4, stream)) != hipSuccess) return e;
        k_batch_amax<S><<<grid_for(T, 1, 1024), 256, 0, stream>>>(x, T, K, ldx, bits);
    } else {
        const topk_geom tg(K, keep);
        unsigned * cb = (unsigned *) (ws + L.o_cb);
        unsigned long long * cand = (unsigned long long *) (ws + L.o_cand);
        if ((e = hipMemsetAsync(cb, 0, (size_t) K * 4, stream)) != hipSuccess) return e;
        k_chan_amax<S><<<dim3(grid_for(K, 256, 1 << 30), grid_for(T, 64, 65535)), 256, 0, stream>>>(x, T, K, ldx, cb);
        k_topk_part<<<tg.G, 256, (size_t) tg.P1 * 8, stream>>>(cb, K, tg.seg, tg.P1, keep, cand);
        if (tg.merge) {
            k_topk_merge<<<1, 1024, (size_t) tg.Gp * tg.Pk * 8, stream>>>(cand, tg.G, keep, tg.Gp, tg.Pk, idx, bits);
        } else {
            k_topk_merge_sort<<<1, 1024, (size_t) tg.P2 * 8, stream>>>(cand, tg.G * keep, tg.P2, keep, idx, bits);
        }
    }
    const int64_t Kg = frank_k_gemm(K, keep);
    const int64_t n = round_up(T, 64) * Kg / 16;
    k_quant_frag<S, true><<<grid_for(n, 256, 1 << 20), 256, 0, stream>>>(x, T, K, ldx, Kg, keep, idx, nullptr, bits, flags, xq, sx, n);
    return hipGetLastError();
}

}   // namespace

struct frank_ctx {
    int device = -1, cus = 0;
    hipModule_t   mod = nullptr, split_mod = nullptr;
    hipFunction_t fn  = nullptr, split_fn  = nullptr;
};

extern "C" {

int64_t frank_k_gemm(const int64_t K, const int keep) { return round_up(K + 2 * (int64_t) std::max(keep, 0), 64); }

size_t frank_frag_bytes(const int64_t rows, const int64_t K, const int keep) {
    return (size_t) round_up(rows, 64) * (size_t) frank_k_gemm(K, keep);
}

// ---- code objects
static hipError_t ctx_load(frank_ctx ** out, const void * gemm, const void * split, const bool files) {
    if (out == nullptr || gemm == nullptr) return hipErrorInvalidValue;
    *out = nullptr;
    frank_ctx * x = new (std::nothrow) frank_ctx();
    if (x == nullptr) return hipErrorOutOfMemory;
    hipError_t e = hipGetDevice(&x->device);
    hipDeviceProp_t p;
    if (e == hipSuccess) e = hipGetDeviceProperties(&p, x->device);
    if (e == hipSuccess && strncmp(p.gcnArchName, "gfx1201", 7) != 0) e = hipErrorInvalidDevice;   // gfx1201 code objects
    if (e == hipSuccess) {
        x->cus = p.multiProcessorCount;
        e = files ? hipModuleLoad(&x->mod, (const char *) gemm) : hipModuleLoadData(&x->mod, gemm);
    }
    if (e == hipSuccess) e = hipModuleGetFunction(&x->fn, x->mod, "frank_fp8_gemm");
    if (e == hipSuccess && split != nullptr) {
        e = files ? hipModuleLoad(&x->split_mod, (const char *) split) : hipModuleLoadData(&x->split_mod, split);
        if (e == hipSuccess) e = hipModuleGetFunction(&x->split_fn, x->split_mod, "frank_fp8_gemm");
    }
    if (e != hipSuccess) {
        frank_ctx_destroy(x);
        return e;
    }
    *out = x;
    return hipSuccess;
}

hipError_t frank_ctx_create(frank_ctx ** ctx, const void * gemm_image, const void * split_image) {
    return ctx_load(ctx, gemm_image, split_image, false);
}

hipError_t frank_ctx_create_from_files(frank_ctx ** ctx, const char * gemm_path, const char * split_path) {
    return ctx_load(ctx, gemm_path, split_path, true);
}

void frank_ctx_destroy(frank_ctx * ctx) {
    if (ctx == nullptr) return;
    if (ctx->split_mod != nullptr) (void) hipModuleUnload(ctx->split_mod);
    if (ctx->mod != nullptr) (void) hipModuleUnload(ctx->mod);
    delete ctx;
}

int frank_ctx_device(const frank_ctx * ctx)    { return ctx ? ctx->device : -1; }
int frank_ctx_cus(const frank_ctx * ctx)       { return ctx ? ctx->cus : 0; }
int frank_ctx_has_split(const frank_ctx * ctx) { return ctx && ctx->split_fn ? 1 : 0; }

// ---- weights
hipError_t frank_weight_scales(const void * w, const frank_type type, const int64_t M, const int64_t K, const int64_t ldw,
                               const unsigned flags, float * scale, hipStream_t stream) {
    if (w == nullptr || scale == nullptr || !type_ok(type, false) || M < 1 || K < 1 || ldw < K) return hipErrorInvalidValue;
    const unsigned grid = grid_for(M, 1, 65536);
    switch (type) {
        case FRANK_TYPE_F32:  k_row_scale<float> <<<grid, 256, 0, stream>>>((const float *)  w, M, K, ldw, flags, scale); break;
        case FRANK_TYPE_F16:  k_row_scale<f16_t> <<<grid, 256, 0, stream>>>((const f16_t *)  w, M, K, ldw, flags, scale); break;
        case FRANK_TYPE_BF16: k_row_scale<bf16_t><<<grid, 256, 0, stream>>>((const bf16_t *) w, M, K, ldw, flags, scale); break;
        default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t frank_weight_quantize(const void * w, const frank_type type, const int64_t M, const int64_t K, const int64_t ldw,
                                 const float * scale, const int keep, const int32_t * keep_idx, uint8_t * w8, hipStream_t stream) {
    if (w == nullptr || w8 == nullptr || !type_ok(type, true) || M < 1 || M > MAX_M || K < 1 || ldw < K) return hipErrorInvalidValue;
    if (keep < 0 || keep > FRANK_KEEP_MAX || keep > K || (keep > 0 && keep_idx == nullptr)) return hipErrorInvalidValue;
    if (type != FRANK_TYPE_E4M3 && scale == nullptr) return hipErrorInvalidValue;
    const int64_t Kg = frank_k_gemm(K, keep);
    if (Kg > MAX_KG) return hipErrorInvalidValue;
    const int64_t n = round_up(M, 64) * Kg / 16;
    const unsigned grid = grid_for(n, 256, 1 << 20);
    switch (type) {
        case FRANK_TYPE_F32:
            k_quant_frag<float, false><<<grid, 256, 0, stream>>>((const float *) w, M, K, ldw, Kg, keep, keep_idx, scale, nullptr, 0u, w8, nullptr, n);
            break;
        case FRANK_TYPE_F16:
            k_quant_frag<f16_t, false><<<grid, 256, 0, stream>>>((const f16_t *) w, M, K, ldw, Kg, keep, keep_idx, scale, nullptr, 0u, w8, nullptr, n);
            break;
        case FRANK_TYPE_BF16:
            k_quant_frag<bf16_t, false><<<grid, 256, 0, stream>>>((const bf16_t *) w, M, K, ldw, Kg, keep, keep_idx, scale, nullptr, 0u, w8, nullptr, n);
            break;
        case FRANK_TYPE_E4M3:
            k_quant_frag<e4m3_t, false><<<grid, 256, 0, stream>>>((const e4m3_t *) w, M, K, ldw, Kg, keep, keep_idx, nullptr, nullptr, 0u, w8, nullptr, n);
            break;
    }
    return hipGetLastError();
}

// ---- activations
size_t frank_act_workspace_bytes(const int64_t K, const int keep) { return act_ws(K, keep).need; }

hipError_t frank_act_quantize(const void * x, const frank_type type, const int64_t T, const int64_t K, const int64_t ldx, const int keep,
                              const unsigned flags, void * workspace, uint8_t * xq, float * sx, int32_t * keep_idx, hipStream_t stream) {
    if (x == nullptr || workspace == nullptr || xq == nullptr || sx == nullptr || !type_ok(type, false)) return hipErrorInvalidValue;
    if (T < 1 || T > MAX_T || K < 1 || ldx < K) return hipErrorInvalidValue;
    if (keep < 0 || keep > FRANK_KEEP_MAX || keep > K || (keep > 0 && keep_idx == nullptr)) return hipErrorInvalidValue;
    if (keep > 0 && !topk_geom(K, keep).ok) return hipErrorInvalidValue;
    if (frank_k_gemm(K, keep) > MAX_KG) return hipErrorInvalidValue;
    char * ws = (char *) workspace;
    switch (type) {
        case FRANK_TYPE_F32:  return act_quantize((const float *)  x, T, K, ldx, keep, flags, ws, xq, sx, keep_idx, stream);
        case FRANK_TYPE_F16:  return act_quantize((const f16_t *)  x, T, K, ldx, keep, flags, ws, xq, sx, keep_idx, stream);
        case FRANK_TYPE_BF16: return act_quantize((const bf16_t *) x, T, K, ldx, keep, flags, ws, xq, sx, keep_idx, stream);
        default: return hipErrorInvalidValue;
    }
}

// ---- the GEMM
int frank_gemm_splits(const frank_ctx * ctx, const int64_t M, const int64_t T, const int64_t Kg) {
    if (ctx == nullptr || ctx->split_fn == nullptr || M < 1 || T < 1 || Kg < 64) return 1;
    const int64_t wgs = ((M + 127) / 128) * ((T + 127) / 128);
    return (int) std::min<int64_t>(std::max<int64_t>(1, Kg / 64 / 3), std::max<int64_t>(1, ctx->cus / wgs));
}

size_t frank_gemm_workspace_bytes(const int64_t M, const int64_t T, const int splits) {
    return splits > 1 ? (size_t) splits * (size_t) M * (size_t) T * sizeof(float) : 0;
}

hipError_t frank_gemm(const frank_ctx * ctx, const uint8_t * w8, const uint8_t * xq, const float * alpha, const float * sx,
                      const float * c, float * y, const int64_t M, const int64_t T, const int64_t Kg, const int splits,
                      void * workspace, const size_t workspace_bytes, hipStream_t stream) {
    if (ctx == nullptr || w8 == nullptr || xq == nullptr || alpha == nullptr || sx == nullptr || y == nullptr) return hipErrorInvalidValue;
    if (M < 1 || M > MAX_M || T < 1 || T > MAX_T || Kg < 64 || Kg % 64 != 0 || Kg > MAX_KG) return hipErrorInvalidValue;
    int dev = -1;
    hipError_t e = hipGetDevice(&dev);
    if (e != hipSuccess) return e;
    if (dev != ctx->device) return hipErrorInvalidDevice;
    const int n = splits == 0 ? frank_gemm_splits(ctx, M, T, Kg) : splits;
    if (n < 1 || n > Kg / 64 || (n > 1 && ctx->split_fn == nullptr)) return hipErrorInvalidValue;
    const uint64_t tiles = (uint64_t) ((M + 127) / 128) * (uint64_t) ((T + 127) / 128);
    if (tiles * (uint64_t) n * 128 > 0xffffffffull) return hipErrorInvalidValue;
    if (n == 1) {
        gemm_args a = { y, c ? c : y, w8, xq, alpha, sx, (uint32_t) M, (uint32_t) T, (uint32_t) Kg, c ? 1.0f : 0.0f };
        return launch_co(ctx->fn, &a, sizeof(a), (unsigned) tiles, stream);
    }
    // hipBLASLt's split of K: the split-K kernel over tiles x slices, slice g's raw sums (the kernel applies neither alpha nor the
    // scale when it splits) at part + g M T; then the post-split sum
    if (workspace == nullptr || workspace_bytes < frank_gemm_workspace_bytes(M, T, n)) return hipErrorInvalidValue;
    float * part = (float *) workspace;
    split_args a = { { part, part, w8, xq, alpha, sx, (uint32_t) M, (uint32_t) T, (uint32_t) Kg, 0.0f }, (uint32_t) n, 0u };
    if ((e = launch_co(ctx->split_fn, &a, sizeof(a), (unsigned) (tiles * n), stream)) != hipSuccess) return e;
    const int64_t elems = M * T;
    k_split_sum<<<grid_for(elems, 256, 1 << 20), 256, 0, stream>>>(part, n, elems, M, alpha, sx, c, y);
    return hipGetLastError();
}

}   // extern "C"
