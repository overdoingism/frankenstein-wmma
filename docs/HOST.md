# Host API: quantization, split K and launches

Written by Claude (AI), 2026-12-11.

The kernels of this repository multiply fp8 operands that are already in their fragment layout (`docs/ABI.md`). `host/` adds
what a caller needs around them to multiply an f32 / f16 / bf16 activation by a weight in a plain row-major layout: the fp8
quantization of both operands straight into the fragment layout, hipBLASLt's split of K for small shapes and its post-split sum,
and the code-object loading and launches. It is the host code of the llama.cpp prefill path these kernels were written for
(fp8 linear layers), without llama.cpp's types: plain pointers, sizes, strides and `hipStream_t`.

**It changes values.** Both operands are rounded to fp8 e4m3 (3 mantissa bits): the result is not that of an f16, bf16 or int8
GEMM on the same inputs, and the difference depends on the data. The kept channels (below) reduce the error of the channels with
the largest activations; they do not remove it.

## Files

| path | what |
|---|---|
| `host/frank_wmma.h` | the API (C; `extern "C"` in C++) |
| `host/frank_wmma.cpp` | its implementation: the quantization kernels, the top-k of the kept channels, the post-split sum, the launches |
| `host/frank_wmma_quant.inc` | internal: the quantization kernel's per-chunk code, shared with its CPU run in `test/refcheck.cpp` |
| `host/frank_ref.hpp` | a CPU reference of every step below (header-only C++, no HIP); exact except the GEMM's own sum |
| `tools/embed.py` | code objects as C arrays (for `frank_ctx_create` without files) |
| `test/hostcheck.cpp` | the API on the GPU, end to end, against the CPU reference and `frank626` |
| `test/refcheck.cpp` | the CPU reference against brute force, and the quantization kernel's chunk code run on the CPU (no GPU) |
| `test/run-standalone-checks.sh` | every GPU check of the API and of the row / token tails (`hostcheck`, `extcheck`, `gsucheck`) |

## Building

- The kernels: `tools/build.sh` (`build/frank_v2.co`, `build/frank_v2_gsu.co`; the latter is optional, without it no split).
- The host code: `host/frank_wmma.cpp` as a HIP source for gfx1201, e.g. `hipcc -O3 -std=c++17 --offload-arch=gfx1201 -c
  host/frank_wmma.cpp` (`tools/build.sh` builds `build/frank_wmma.o`), or in CMake `set_source_files_properties(frank_wmma.cpp
  PROPERTIES LANGUAGE HIP)`. The quantization kernels use RDNA4's fp8 conversion instructions; built for another target they trap.
- Not with `-ffast-math` or `-fno-hip-fp32-correctly-rounded-divide-sqrt`: the scales are correctly rounded f32 divisions. The
  file turns floating-point contraction off itself (`#pragma clang fp contract(off)`), so no product is fused into a sum the
  source does not spell out.
- The code objects either from files (`frank_ctx_create_from_files`) or compiled in: `python3 tools/embed.py out.c
  build/frank_v2.co build/frank_v2_gsu.co` defines `frank_v2_co[]` and `frank_v2_gsu_co[]` (and `..._size`) for
  `frank_ctx_create(&ctx, frank_v2_co, frank_v2_gsu_co)` (`hipModuleLoadData`).

## Using it

```c
#include "frank_wmma.h"

frank_ctx * ctx;
frank_ctx_create(&ctx, frank_v2_co, frank_v2_gsu_co);   /* once per device, with that device current */

/* a weight: M rows of K f16 values, row stride K; the activations: T rows of K f32 values, row stride K */
const int     keep = frank_keep_default(K);              /* 64 kept channels for K >= 1024, else none */
const int64_t Kg   = frank_k_gemm(K, keep);              /* K as the GEMM sees it */

/* once per weight: its row scales (= the GEMM's alpha) */
frank_weight_scales(w, FRANK_TYPE_F16, M, K, K, 0, scale, stream);

/* per batch */
frank_act_quantize(x, FRANK_TYPE_F32, T, K, K, keep, FRANK_POW2, act_ws, xq, sx, idx, stream);
frank_weight_quantize(w, FRANK_TYPE_F16, M, K, K, scale, keep, idx, w8, stream);   /* once per weight when keep is 0 */
const int n = frank_gemm_splits(ctx, M, T, Kg);
frank_gemm(ctx, w8, xq, scale, sx, NULL, y, M, T, Kg, n, gemm_ws, frank_gemm_workspace_bytes(M, T, n), stream);
```

| buffer (device) | size | written by |
|---|---|---|
| `scale` | `M` floats | `frank_weight_scales` (or the caller's own scales for `FRANK_TYPE_E4M3` weights) |
| `act_ws` | `frank_act_workspace_bytes(K, keep)` | scratch of `frank_act_quantize` |
| `xq` | `frank_frag_bytes(T, K, keep)` | `frank_act_quantize` |
| `sx` | 1 float | `frank_act_quantize` |
| `idx` | `keep` int32 (none when `keep` is 0) | `frank_act_quantize` |
| `w8` | `frank_frag_bytes(M, K, keep)` | `frank_weight_quantize` |
| `gemm_ws` | `frank_gemm_workspace_bytes(M, T, n)` (0 when `n` is 1) | scratch of `frank_gemm` |
| `y` | `T` rows of `M` floats, row stride `M` | `frank_gemm` |

- Several weights reading the same activations (Q / K / V, gate / up): one `frank_act_quantize`, then `frank_weight_quantize` and
  `frank_gemm` per weight with the same `idx`.
- The residual: `c` (`T` rows of `M` floats, may be `y`) is added at the end of the GEMM.
- Every call is ordered on its stream; none allocates or synchronizes (a HIP graph can capture them). The context is read-only
  after creation; calls from several threads need their own buffers.
- Errors: `hipErrorInvalidValue` for arguments out of range (nothing runs), `hipErrorInvalidDevice` for a call on another device
  than the context's; otherwise the launches' status.

## Numerics

`fp8()` is the conversion to e4m3 (OCP: bias 7, largest 448, subnormals down to 2^-9, no infinities) with rounding to the nearest
value of the e4m3 grid, ties to even; a value up to 464 rounds to 448 (the scaled maximum of a row or a batch lands at 448 times
1 plus a few ulps). `fl()` is one f32 rounding (to nearest even). f16 and bf16 inputs are converted to f32 exactly.

1. **Weight row scale.** `a_m = max_k |w[m][k]|` (exact; NaNs ignored); with `FRANK_POW2` (weights: off in the llama.cpp path)
   `a_m` is first rounded up to `448 * 2^k`. `scale[m] = fl(a_m / 448)`, or 1 when `a_m` is 0. `inv_m = fl(1 / scale[m])`.
2. **Weight bytes.** `W8[m][k] = fp8(fl(w[m][k] * inv_m))`. E4M3 weights are copied.
3. **Activation scale.** `a = max |x|` over the whole batch (NaNs ignored); with `FRANK_POW2` (activations: on in the llama.cpp
   path) `a` is first rounded up to `448 * 2^k` (then `448 / a` and `a / 448` are exact powers of two, and the batch's grid only
   moves when its maximum crosses a power of two). `sx = fl(a / 448)`, or 1 when `a` is 0; `inv = fl(448 / a)`, or 0 when `a` is 0
   (not `1 / sx`).
4. **Activation bytes.** `X8[t][k] = fp8(fl(x[t][k] * inv))`.
5. **Kept channels** (`keep > 0`). The `keep` channels `c_j` with the largest `max_t |x[t][c]|`, largest first, ties to the
   lower channel; the batch maximum `a` is that of `c_0`. Two more operand columns per kept channel:

   | column | weight row `m` | activation row `t` |
   |---|---|---|
   | `K + j` | `W8[m][c_j]` | `RX8 = fp8(fma(x[t][c_j], inv, -X8[t][c_j]))` |
   | `K + keep + j` | `EW8 = fp8(fma(w[m][c_j], inv_m, -W8[m][c_j]))` | `X8[t][c_j]` |

   so the sum gains `W8 * RX8 + EW8 * X8` for each kept channel: both operands' rounding errors of that channel, up to the
   second-order term `EW8 * RX8`. Each residual is the exact product minus the fp8 value, rounded once (a fused multiply-add),
   then to fp8. E4M3 weights have no residual (`EW8 = 0`).
6. **Columns** up to `Kg = K + 2 keep` rounded up to 64, and rows up to the next multiple of 64: zero bytes.
7. **The GEMM.** `sum = sum_k W8[m][k] X8[t][k]` over the `Kg` columns: every product is exact, the sum is accumulated in f32 by
   the WMMA instructions in the kernel's fixed order (that of hipBLASLt's solution 626 for that `Kg`: K blocks from a start that
   depends on the token tile `t / 128` only; not on `M`, `T`, the data or the run).
   - One pass: `y = fl(fl(fl(fl(sum * sx) * scale[m]) + c) + 0)` (without `c`: no addition of `c`; the `+ 0` turns a `-0` into
     `+0`). Bit for bit hipBLASLt's solution 626 (index 131358 in hipBLASLt 100401) with an alpha vector and a B scale on the same
     fp8 operands, when hipBLASLt runs it in one pass.
   - Split in `n` slices (`frank_gemm_splits`: hipBLASLt's own choice for its solution 626, `min(max(1, floor(Kg / 64 / 3)),
     max(1, floor(CUs / workgroups)))`): slice `g` sums the 64-column blocks `g, g + n, g + 2n, ...` in f32 as above;
     `s = fl(...fl(fl(0 + P_0) + P_1)... + P_(n-1))`, `y = fl(fl(fl(s * sx) * scale[m]) + c)`. Bit for bit hipBLASLt's split
     of K (`docs/ABI.md`, "Split K").
   - The same inputs give the same bits on every run (no atomics in any sum; the amaxes are maxima).

`host/frank_ref.hpp` implements steps 1 to 6 and the split's sum exactly; `test/hostcheck.cpp` compares the GPU's scales, kept
channels and every byte of both operand buffers with it, and the GEMM with `frank626` on row-major copies of the same bytes (one
pass and per slice).

### The llama.cpp path's numbers

The prefill path these kernels were written for: weights dequantized from their quantized blocks to f16 (ggml's `to_fp16`), the
activations in f32. The same numbers come from `FRANK_TYPE_F16` weights without `FRANK_POW2`, `FRANK_TYPE_F32` activations with
`FRANK_POW2`, `keep = frank_keep_default(K)`, the split-K kernel loaded and `splits = 0` (or `frank_gemm_splits`), and `c` for a
residual addition fused into the GEMM: the same formulas, in the same order, and the same kernels.

## Row, token and K tails

- **Weight rows `M` and tokens `T`: any number from 1** (`docs/ABI.md`, "Row and token tails"). The quantizers write whole
  64-row groups (the extra rows zero); the GEMM reads whole groups and stores only the rows and tokens that exist. The rows of a
  projection split over GPUs (20 or 24 rows per card), 260 / 324-row projections, a token count of a third of a batch: nothing to
  do but size the buffers with `frank_frag_bytes`.
- **`K`: any number from 1**: `Kg` is `K + 2 keep` rounded up to 64, the extra columns zero. A zero column adds `+0` products;
  the result is that of the kernel (and of hipBLASLt's solution 626) over `Kg` columns, not hipBLASLt's tail loop over `K`.
- A tile is 128 x 128 outputs: a shape much smaller than that in `M` or `T` runs a mostly empty tile (the split of K offsets this
  for small `M` x `T`). The speed of such shapes is not measured here.

## Limits

- `M <= 2^22`, `T < 2^31`, `Kg <= 2^24`; `ceil(M / 128) * ceil(T / 128) * n * 128 < 2^32`.
- Kept channels: `keep <= 248` and `keep <= K`; `K <= 4096 * min(64, floor(4096 / keep))` (262,144 at 64).
- Buffers as `hipMalloc` returns them (the kernels move 16 bytes at a time; `y`, `c` at least 4-byte aligned). Inputs at least
  2-byte (f16, bf16) or 4-byte (f32) aligned.
- Finite inputs. A NaN is ignored by the maxima but converts to a NaN byte; an infinite value makes a scale infinite.

## Not covered

- **Routed MoE experts** (grouped GEMMs over expert ids): no grouped kernel, and converting expert weights to fp8 per batch
  costs more than it saves at the few tokens each expert gets.
- **BF16 or f16 GEMMs**: bf16 and f16 are input types only; every GEMM here is fp8 x fp8.
- **Gated activations**: the fused SwiGLU and GeGLU kernels (`frank_v2_glu`, `frank_v2_geglu` and, with f16 output, `frank_v2_glu16`, `frank_v2_geglu16`; `docs/ABI.md`, "fp8 GEMM with a GLU"): the host API does not drive
  them; a caller can launch them per `docs/ABI.md` with weights interleaved by four rows.
- **The output epilogue kernels** (bf16 / f16 output, per-token scale, bias) and the int8 kernels: not driven by the host API.
- **Per-token or per-block activation scales**: one scale per batch (the GEMM's B scale is one value).
- **Multi-GPU**: the caller's job -- one context per device, its own split of the weights or tokens and its own reduction;
  `frank_gemm_splits` uses each device's own CU count.
- **Quantized weight formats** (k-quants, MXFP4, ...): the caller dequantizes them to f16 / bf16 / f32 first (or passes fp8
  e4m3 with its own scales).
- **Other GPUs**: the code objects are gfx1201's; the bit-for-bit statements were made with hipBLASLt 100401 (ROCm 10.0).

## Checks

- `build/refcheck` (CPU, part of `tools/build.sh`'s outputs): the e4m3 conversion against a search of the grid (2 million values,
  every midpoint), f16 decoding, the power-of-two amax, the fragment layout, the slices of K, the kept channels, and the
  quantization kernel's own chunk code run on the CPU against the reference (every byte).
- `test/run-standalone-checks.sh` (GPU): builds, then `refcheck`, `extcheck` (v2 against `frank626` and against hipBLASLt at the
  tails), `gsucheck` (the split-K kernel against hipBLASLt's split at the tails) and `build/hostcheck` (the API end to end).
