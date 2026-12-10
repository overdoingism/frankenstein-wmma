/* frank_wmma.h: a small host API around the fp8 GEMM kernels of this repository (gfx1201): weights and activations quantized to
 * fp8 e4m3 straight into the kernels' fragment layout, the GEMM with hipBLASLt's split of K and its post-split sum, code-object
 * loading and the launches.  Plain C types: pointers, sizes, strides, hipStream_t.  Usage and numerics: docs/HOST.md.
 *
 *   y[t][m] = alpha[m] * sx * sum_k w8[m][k] x8[t][k]   (+ c[t][m])
 *     w8: the weight, M rows of K values, fp8 e4m3 with one scale per row (alpha = the row scales)
 *     x8: the activations, T rows (tokens) of K values, fp8 e4m3 with one scale for the whole batch (sx)
 *
 * The quantization changes values: the result is not that of an f16 / bf16 / int8 GEMM on the same inputs.
 * Written by Claude (AI), 2026-12-11.  MIT (LICENSE). */
#pragma once

#include <hip/hip_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* element types of the inputs */
typedef enum frank_type {
    FRANK_TYPE_F32  = 0,
    FRANK_TYPE_F16  = 1,
    FRANK_TYPE_BF16 = 2,
    FRANK_TYPE_E4M3 = 3   /* weights only: already fp8 e4m3 (OCP, max 448); copied, the caller's own scales go to alpha */
} frank_type;

/* flags of frank_weight_scales / frank_act_quantize */
#define FRANK_POW2 1u   /* the amax a scale is taken from is first rounded up to 448 * 2^k: the scale is a power of two */

#define FRANK_KEEP_MAX 248   /* the most kept channels (frank_act_quantize) */

/* the kept-channel count the llama.cpp prefill path these kernels were written for uses: 64 for K >= 1024, else none */
static inline int frank_keep_default(int64_t K) { return K >= 1024 ? 64 : 0; }

/* ---- sizes ---------------------------------------------------------------------------------------------------------------- */

/* K as the GEMM sees it: K + 2 keep (the kept channels' extra columns), rounded up to a multiple of 64 (zero columns) */
int64_t frank_k_gemm(int64_t K, int keep);

/* bytes of one operand in the fragment layout: rows rounded up to 64 (zero rows) times frank_k_gemm(K, keep) */
size_t frank_frag_bytes(int64_t rows, int64_t K, int keep);

/* byte offset of element (row r, column c) of an operand in the fragment layout with Kg = frank_k_gemm(K, keep) columns:
 * rows in groups of 64, 64 * Kg bytes per group; in a group 4 KB per 64-column block; in a block 8 pieces of 512 bytes, piece
 * 4 h + j holding rows 4 i + j (i = 0..15) and columns 32 h .. 32 h + 31 of the block, 16 bytes per lane l = i + 16 * (column
 * bit 4) (docs/ABI.md, "The fragment layout") */
static inline size_t frank_frag_offset(int64_t r, int64_t c, int64_t Kg) {
    const int64_t g = r >> 6, rr = r & 63, b = c >> 6, cc = c & 63;
    const int64_t l = (rr >> 2) + 16 * ((cc >> 4) & 1);
    return (size_t) ((((g * (Kg >> 6) + b) * 8 + 4 * (cc >> 5) + (rr & 3)) * 512) + 16 * l + (cc & 15));
}

/* ---- code objects --------------------------------------------------------------------------------------------------------- */

typedef struct frank_ctx frank_ctx;

/* Loads the GEMM kernels on the current device (a gfx1201): gemm_image = frank_v2.co (required), split_image = frank_v2_gsu.co
 * (optional, NULL: no split of K) as code-object images in memory (hipModuleLoadData; tools/embed.py writes them into a C file),
 * or from files.  One context per device: the caller makes that device current for every call that takes the context. */
hipError_t frank_ctx_create(frank_ctx ** ctx, const void * gemm_image, const void * split_image);
hipError_t frank_ctx_create_from_files(frank_ctx ** ctx, const char * gemm_path, const char * split_path);
void       frank_ctx_destroy(frank_ctx * ctx);
int        frank_ctx_device(const frank_ctx * ctx);      /* the device it was made on */
int        frank_ctx_cus(const frank_ctx * ctx);         /* the device's compute units as HIP reports them (multiProcessorCount) */
int        frank_ctx_has_split(const frank_ctx * ctx);   /* the split-K kernel is loaded */

/* ---- weights -------------------------------------------------------------------------------------------------------------- */

/* scale[m] = a > 0 ? a / 448 : 1, a = max_k |w[m][k]| (NaNs ignored; with FRANK_POW2 rounded up to 448 * 2^k first).
 * w: M rows of K values of type F32 / F16 / BF16, row stride ldw elements (>= K).  scale: M floats (device).  The scales are the
 * GEMM's alpha.  They depend on the weight only: take them once. */
hipError_t frank_weight_scales(const void * w, frank_type type, int64_t M, int64_t K, int64_t ldw, unsigned flags, float * scale,
                               hipStream_t stream);

/* w8 (frank_frag_bytes(M, K, keep) bytes, device) = the weight in the fragment layout:
 *   column c < K:                 fp8(w[m][c] / scale[m])           (w[m][c] * (1 / scale[m]), one f32 product, then e4m3)
 *   column K + j (j < keep):      fp8(w[m][ch_j] / scale[m])        the kept channel ch_j = keep_idx[j] again
 *   column K + keep + j:          fp8(w[m][ch_j] / scale[m] - that) its rounding residual (one fused multiply-add)
 *   padding rows and columns:     0
 * keep_idx: the kept channels of the activations this weight multiplies (frank_act_quantize; device; NULL when keep is 0).
 * type E4M3: the bytes are copied (scale unused, may be NULL), the residual columns are 0.  Without kept channels the result
 * depends on the weight only (convert once); with them, on every batch's channels. */
hipError_t frank_weight_quantize(const void * w, frank_type type, int64_t M, int64_t K, int64_t ldw, const float * scale, int keep,
                                 const int32_t * keep_idx, uint8_t * w8, hipStream_t stream);

/* ---- activations ---------------------------------------------------------------------------------------------------------- */

/* workspace bytes of frank_act_quantize (device memory, no initial contents needed) */
size_t frank_act_workspace_bytes(int64_t K, int keep);

/* The activations x (T rows of K values, type F32 / F16 / BF16, row stride ldx elements >= K) to fp8 with one scale for the batch:
 *   a  = max |x| over the batch (NaNs ignored; with FRANK_POW2 rounded up to 448 * 2^k)
 *   *sx = a > 0 ? a / 448 : 1 (device float: the GEMM's scale of x8);  inv = a > 0 ? 448 / a : 0
 *   xq (frank_frag_bytes(T, K, keep) bytes, device), fragment layout:
 *     column c < K:            fp8(x[t][c] * inv)
 *     column K + j (j < keep): fp8(x[t][ch_j] * inv - fp8(x[t][ch_j] * inv))  the kept channel's rounding residual
 *     column K + keep + j:     fp8(x[t][ch_j] * inv)
 *     padding rows and columns: 0
 *   keep_idx (keep int32, device): the keep channels with the largest max |x| over the batch, largest first (ties: the lower
 *   channel), 0 <= keep <= min(K, FRANK_KEEP_MAX); NULL when keep is 0.
 * With kept channels the GEMM adds w8 * rx8 + ew8 * x8 for those channels: their weight and activation rounding errors are
 * corrected up to the second-order term.  K up to 4096 * min(64, 4096 / keep) with kept channels. */
hipError_t frank_act_quantize(const void * x, frank_type type, int64_t T, int64_t K, int64_t ldx, int keep, unsigned flags,
                              void * workspace, uint8_t * xq, float * sx, int32_t * keep_idx, hipStream_t stream);

/* ---- the GEMM ------------------------------------------------------------------------------------------------------------- */

/* hipBLASLt's split of K for this shape (Kg = frank_k_gemm(K, keep)): min(max(1, floor(Kg / 64 / 3)), max(1, floor(CUs /
 * workgroups))), workgroups = ceil(M / 128) * ceil(T / 128); 1 without the split-K kernel */
int frank_gemm_splits(const frank_ctx * ctx, int64_t M, int64_t T, int64_t Kg);

/* workspace bytes of frank_gemm with that many slices (0 for 1) */
size_t frank_gemm_workspace_bytes(int64_t M, int64_t T, int splits);

/* y (T rows of M floats, row stride M, device) = alpha[m] * sx * sum_k w8[m][k] xq[t][k] (+ c[t][m]):
 *   w8, xq: fragment layout with Kg columns (a multiple of 64; frank_k_gemm(K, keep) of the same K and keep for both)
 *   alpha:  M floats (device; the weight's row scales); sx: one float (device; from frank_act_quantize)
 *   c:      NULL, or T rows of M floats added at the end (the residual; may be y itself)
 *   splits: 0 = frank_gemm_splits(), 1 = one pass over K, n > 1 = n slices of K (needs the split-K kernel, n <= Kg / 64)
 *   workspace: frank_gemm_workspace_bytes(M, T, splits actually used) bytes (device), or NULL when that is 0
 * The sum is the kernel's f32 accumulation (its fixed order over K).  One pass: y = ((sum * sx) * alpha[m] (+ c)) + 0, each
 * operation rounded on its own (the + 0 turns a -0 into +0), as hipBLASLt's kernel; split: s = ((0 + sum_0) + sum_1) + ...
 * over the slices in order, y = (s * sx) * alpha[m] (+ c), each operation rounded on its own (hipBLASLt's post-split kernel). */
hipError_t frank_gemm(const frank_ctx * ctx, const uint8_t * w8, const uint8_t * xq, const float * alpha, const float * sx,
                      const float * c, float * y, int64_t M, int64_t T, int64_t Kg, int splits, void * workspace,
                      size_t workspace_bytes, hipStream_t stream);

#ifdef __cplusplus
}
#endif
