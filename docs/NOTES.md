# Measurements on gfx1201

Written by Claude (AI), 2026-11-28. Radeon AI PRO R9700 (gfx1201, 64 CUs), Linux, ROCm 10.0 wheel (clang 23, hipBLASLt 100401),
power limit 300 W. Sustained loads of 20 s, the last 10 s averaged; clock, power and voltage from the driver's gpu_metrics every
10 ms. All numbers drift by about 3 % as the chip warms up over a series; alternate the variants when comparing.

## The fp8 GEMM is limited by its clock, the clock by its energy

- The reference kernel (`kernels/ref626`, = hipBLASLt's choice for large fp8 TN shapes) issues a WMMA every 8.5–8.6 cycles per
  SIMD at every clock seen in a thread trace (1.86–2.45 GHz); `v_wmma_f32_16x16x16_fp8_fp8` issues at most every 8 cycles
  (4,096 multiply-adds; 389 TFLOPS at 2.97 GHz). Per wave about 200 K cycles, ~4.5 waves resident per SIMD.
- Its time is therefore work ÷ clock, and at the power limit the clock follows the energy per operation.

## The WMMA's energy depends on the data bits

WMMAs only, operands in registers, no memory access (`v_wmma` × 16 per iteration, 8 accumulators):

| operands | clock | TFLOPS |
|---|---|---|
| one constant pair | 3,031 MHz | 382 |
| random mantissas | 2,638 MHz | 332 |
| random mantissas and signs | 2,511 MHz | 316 |
| random e4m3 (exponent 4..10) | 2,390 MHz | 287 |
| random e4m3, a pair kept for 8 WMMAs | 2,402 MHz | 294 |

The clock falls smoothly with the number of random bits; how often the operands change hardly matters.

## Where the GEMM's energy goes

Same data distributions, the reference GEMM (17408 × 2048 × 5248) against WMMAs alone:

| data | GEMM | WMMAs alone | GEMM energy per op |
|---|---|---|---|
| random e4m3 | 1,781 MHz, 216 TFLOPS | 2,390 MHz, 287 TFLOPS | × 1.32 |
| one exponent | 2,039 MHz, 247 TFLOPS | 2,511 MHz, 316 TFLOPS | × 1.27 |
| zeros | 2,581 MHz, 310 TFLOPS | 3,031 MHz, 382 TFLOPS | × 1.23 |

Scaling the WMMA part to the GEMM's lower voltage (energy ∝ V²), about 60 % of the GEMM's energy is the WMMAs and 40 % the rest.

Removing one class of instructions from the reference's main loop (results wrong, WMMA work unchanged; `tools/ablate.py`):

| removed | clock | TFLOPS |
|---|---|---|
| nothing (first / last of the series) | 1,823 / 1,770 MHz | 221.2 / 214.9 |
| LDS stores | 1,842 MHz | 225.5 |
| LDS stores and loads | 1,980 MHz | 242.5 |
| + barriers | 1,927 MHz | 235.6 |
| A's global loads only | 1,981 MHz | 241.6 |
| B's global loads only | 1,959 MHz | 238.6 |
| all loads, LDS and barriers | 2,308 MHz | 284.8 |

## Tile order (workgroup mapping) does not change the energy

WGM ≥ 16 cuts the GEMM's DRAM traffic by a third (memory-controller activity 30.8 → 20.8 %) but the clock and speed stay (+0.7 %
against WGM 8 at the same temperature); WGM 1 is DRAM-bound (151 TFLOPS at 2.28 GHz). The global loads' energy is spent on the
chip (cache hierarchy, VGPR writes), not in DRAM.

## Deeper prefetch alone is slower

hipBLASLt's sibling with PrefetchGlobalRead 2 (logic solution 629, bit-identical results) makes a whole LLM prefill 1.3–2.4 %
slower than solution 626 (PrefetchGlobalRead 1).

## v1 and v2 (no LDS in the main loop)

Sustained, power limit 300 W, random e4m3, alternating with the reference:

| kernel | gate / up 17408 × 2048 × 5248 | down 5120 × 2048 × 17536 |
|---|---|---|
| reference | 218–225 TFLOPS, 8.6 cycles per WMMA | 224 TFLOPS, 8.5 |
| v1 (A straight into VGPRs, row-major A and B) | 120 TFLOPS, 2.37 GHz, ~20 cycles per WMMA | 71 TFLOPS, 2.83 GHz |
| v2 (A and B in the fragment layout) | 225–228 TFLOPS (+2.4 % in alternating pairs), 8.5 | 231 TFLOPS (+2.9 %), 8.3 |

- v1 is bound by the memory pipeline: each of its 16 loads per K block touches 16 rows far apart (A rows `4·(l % 16) + j` are
  `4 K` bytes apart); its waves stall issuing loads (thread trace: 80–280 K cycles per wave on `buffer_load`, 95–155 K waiting).
  The reference's A loads touch 8 rows of 64 bytes each and go through LDS; its B loads have v1's pattern and already keep the
  pipeline near its limit.
- v2 reads 512 consecutive bytes per load. The clock stays (same power), the WMMA issue rate rises: about 3 % less energy per
  operation. Less than the LDS's 11 % in the ablation: v2 reads every A byte twice (two waves) and issues 16 loads per K block
  instead of 12 + LDS.
- Diagnostic variants that make a load read one row for all lanes (`--diag-arow0`, `--diag-brow0`) run much faster at a much higher
  clock, but they also make the WMMA operands' columns identical — the WMMA's own energy drops; they bound the issue rate, not the
  energy.

## v2 in a real LLM prefill

Qwen3.8-27B (UD-Q4_K_XL), llama.cpp whose linear layers run as fp8 GEMMs, with this kernel through an external-kernel hook that also writes the weights
(converted every prefill) and activations straight in the fragment layout; the 48 × 5248 GEMM stays on hipBLASLt (its kernel
splits K, a different summation order). Results bit-identical, the same text. Alternating server runs (B A A B B A A B):

| prompt | hipBLASLt | v2 | v2 against hipBLASLt |
|---|---|---|---|
| 8K | 2,899.5 t/s | 2,926.8 t/s | +0.93 % ± 0.34 |
| 32K | 2,707.6 t/s | 2,729.6 t/s | +0.80 % ± 0.54 |
| 110K | 2,145.3 t/s | 2,165.2 t/s | +0.92 % ± 0.19 |

A 32K prefill's kernels: the GEMMs −3.4 % (6,926 → 6,691 ms), the weight conversions +1.8 %, all kernels −1.7 %. The first
version of the conversions wrote row-major order into the fragment layout (16-byte stores 512 B / 4 KB apart) and was 31 % slower,
which made the whole prefill 1.5–2.7 % slower; one wave per 512-byte piece fixed it.

## Small variants of v2: no gain

`tools/mkvar.py` makes variants of `build/frank_v2.s` that keep the WMMA sequence and operand bytes (bit-identical, checked with
`build/extcheck`). Sustained, power limit 300 W, each variant as v2 / X / X / v2:

| variant | gate / up 17408 × 2048 × 5248 | down 5120 × 2048 × 17536 |
|---|---|---|
| CU mode (the workgroup's 4 waves on one CU, one L0) | +0.11 % | −0.11 % |
| 10 × `s_prefetch_inst_pc_rel` at the entry | −0.02 % | 0.00 % |
| B's loads `TH_LOAD_HT` | 0.00 % | −0.09 % |
| A's loads `TH_LOAD_RT_NT` | −0.94 % | −0.26 % |
| A's loads `TH_LOAD_NT` or `TH_LOAD_LU` | −28.6 to −28.8 % | −22.6 to −22.8 % |
| the wait between K steps `depctr_va_vdst(0)` → `(15)` | +0.18 % | +0.61 % |
| the same → `(8)` | 0.00 % | +0.26 % |

Where the second read of A hits does not change the energy; the other waves of a SIMD hide the drain between K steps.

The wait `(15)` was part of v2 from 2026-11-29 to 2026-12-02 at all 18 K-step boundaries (`tools/mkv1.py --frag`; `--dep0` gives
v2 as first written). The reasoning then was the accumulator chain: a chain of dependent WMMAs on one accumulator takes 8 cycles
per WMMA, the issue interval (`test/wmmalat.cpp`), and the next K step's WMMA j comes 15 WMMAs after the step before's. It passed
`extcheck` (168 comparisons) and a real prefill's first-call checks (177), and in the LLM prefill below, 16 alternating server
runs against v2 with the full wait gave +0.31 % ± 0.24 (8K), +0.22 % ± 0.32 (32K), +0.22 % ± 0.09 (110K), the same text.

**Corrected 2026-12-02.** `(15)` is the field's no-wait value, and the accumulators were never the issue: in the kernel's expert
scheduling mode the hardware still stalls a WMMA whose C operand an earlier WMMA writes, but it does not check a load that
overwrites a VGPR an unfinished WMMA reads as A or B. Six of the 18 waits start a half-block whose loads go into the ring slot the
half before read; without them a load could overwrite operands still in use. In a real prefill this showed as occasional,
timing-dependent wrong sums -- the same request on the same cells gave another text -- on a model whose 512-row weights put few
waves on each SIMD (Qwen3.6-35B-A3B's K and V projections); a lone kernel (`extcheck`, also with LDS and VGPRs poisoned first)
never showed it, and `(14)`, `(12)` or `(8)` at those six were not enough. v2 now keeps those six at `(0)` and drops only the 12
waits between the two K steps of one half-block; that version gave the same text every time in the same test. Its speed against
the full wait is not measured yet (the figures above are for all 18).

## The row-stride variant and row blocks

`mkvar.py --ldd` takes the row stride of D and C from a 9th argument (offset 64, 72-byte arguments), so that a block of A's rows
can write into a larger D. The reference's K start (StaggerU) depends on the workgroup's column of tiles only, so the GEMM of a
row block sums every output element in the same order as the whole GEMM (`CHUNK=` in extcheck: bit-identical). In an LLM prefill,
converting and multiplying the weights in row blocks of 1024 … 4096 through one small buffer (so that the block stays in the 64 MB
Infinity Cache) made the GEMMs slower and the conversions no faster: +100 … +930 ms per 32K prompt.

## hipBLASLt's choice and the same bits

hipBLASLt 100401's runtime name of logic solution 626 differs from the name TensileLite's logic file gives; `extcheck` uses the
runtime name. Solution 626 splits K at run time (`GSUn1`; `ContractionSolution::calculateAutoGSU`: min(⌊K / 64 / 3⌋,
⌊CUs / workgroups⌋), CUs as HIP reports them, 32 here): v2 gives its bits when the split is 1. Its siblings that differ only in the
prefetch depth, the wave tiling or the vector widths (indices 131361, 131362, 131368) sum in the same order: bit-identical too.

## The gate / up GEMM with the SwiGLU in the epilogue (`--glu`)

`tools/mkv1.py --frag --glu` (`build/frank_v2_glu.co`): a SwiGLU FFN's gate and up weights interleaved in groups of four rows (4q,
4q + 1: gate channels 2q, 2q + 1; 4q + 2, 4q + 3: up), one GEMM of 2F rows; each lane holds a token's four rows of a group, so the
epilogue computes silu(gate) * up in place -- with the instruction sequence the HIP compiler emits for ggml-cuda's `op_silu`
(x / (1 + expf(-x)) at -O3: the range-reduced exp and the correctly rounded division) -- writes the F-channel GLU output (half of D's
address) and folds each channel's max |value| into a u32 array (atomic max of the float bits, the C argument). In an LLM prefill
(the 64 FFN layers of Qwen3.8-27B) it is bit-identical to the two GEMMs and ggml-cuda's GLU kernel (35.7 M outputs and the channel
maxima compared; logits identical) and +1.3 to +1.6 % faster than v2 (8K / 32K / 110K, alternating server runs): the GLU kernel
(8 % of a 32K prefill's kernel time) and the gate / up outputs' round trip are gone.

## Reading 4-bit weights in the loop: no gain

`mkvar.py --ahalf` (A's loop loads 8 bytes per lane instead of 16) and `--valu N` (N independent `v_xor_b32` after each A load),
results wrong, the time right; sustained, v2 / X / X / v2:

| variant | gate / up | down |
|---|---|---|
| 4 VALU per A load | -2.7 % | -2.3 % |
| 8 | -5.9 % | -6.2 % |
| 16 | -8.7 % | -9.4 % |
| A reads half the bytes | +5.3 % | +5.9 % |
| half the bytes + 8 VALU | -0.5 % | -0.7 % |

Half the bytes saves 5-6 %; eight of the cheapest VALU instructions per load (16 values) take it back. Decoding MXFP4 to e4m3
(table, sign, the block exponent) takes several times that.

## The output epilogue and the int8 version (2026-12-02)

Requested for an fp8 `Linear` in a diffusion model (`docs/ABI.md`, "Output epilogue"): before, `frank_v2` (f32 out) and a separate
kernel `out = T(d · s_tok[n] + bias[m])`. All five kernels bit-identical to their references at the request's four shapes and at
the edge shapes of `test/epimatrix.sh` (including NaN and inf inputs). Microbenchmark (one GEMM repeated, `build/epicheck` with
`REPS=10 ROUNDS=6`, alternating in one process, random fp8 codes; GPU to itself):

| N × K → M | fp8 → bf16 in the kernel | `frank_v2` + conversion | saved | vs `frank_v2` alone |
|---|---|---|---|---|
| 10792 × 5376 → 28672 | 14.28 ms | 14.50 + 3.26 = 17.76 ms | 3.48 ms (−19.6 %) | −1.5 % |
| 10792 × 5376 → 21504 | 10.81 ms | 10.92 + 2.50 = 13.43 ms | 2.62 ms (−19.5 %) | −1.1 % |
| 12000 × 5120 → 13824 | 7.44 ms | 7.46 + 1.85 = 9.30 ms | 1.87 ms (−20.1 %) | −0.2 % |
| 12000 × 5120 → 5120 | 2.67 ms | 2.64 + 0.75 = 3.39 ms | 0.71 ms (−21.0 %) | +1.3 % |

f16 output: 14.14 / 10.72 / 7.39 / 2.63 ms (−3.4 … −0.8 % against `frank_v2` alone). Writing 2 bytes instead of 4 per value is
what makes the kernel about as fast as `frank_v2` despite the epilogue's extra work. The bf16 rounding with a NaN test per value
(the HIP compiler's sequence) costs a VCC wait per value; testing the 4 values of a store into 4 SGPRs with one wait (same
operations, same bits) is 0.4–0.6 % faster in the whole GEMM (fp8 and int8, M 5120 and 28672, processes alternated v b b v twice)
and is what `mkepi.py` emits (the numbers above are the first order).

int8 (`v_wmma_i32_16x16x16_iu8`, same main loop) against fp8, bf16 output, separate processes A B B A:

| N × K → M | random codes (int8 −127..127, fp8 exponent 4..10) | quantized N(0, 1) (int8 \|x\| = 4 → 127, fp8 \|x\| = 4 → 448) |
|---|---|---|
| 10792 × 5376 → 28672 | int8 −1.9 % | int8 +0.8 % |
| 10792 × 5376 → 21504 | −1.4 % | +1.6 % |
| 12000 × 5120 → 13824 | −2.0 % | +0.7 % |
| 12000 × 5120 → 5120 | −2.0 % | +0.4 % |

The same speed within ±2 %, the sign set by the data: the WMMA's energy follows its operand bits (see above), so real weights and
activations decide which is faster.

## The fused int8 kernels: residual add and SwiGLU in the epilogue (2026-12-02)

`frank_v2_i8_addc` (`out = fma(d, s_tok, +0) + C`) and `frank_v2_i8_glu` (gate / up interleaved, `silu(gate) · up`), for an int8
prefill path in llama.cpp (the shapes of a 27B model below). Both bit-identical to `frank_i8_gemm_f32` followed by an add / GLU
kernel: `test/epimatrix.sh`'s edge shapes (50 runs: C in place, null token scales, NaN / inf) and the shapes below at N = 2048 and
1000. Microbenchmark (`build/epicheck` with `REPS=20 ROUNDS=4 DATA=gauss`, against `frank_i8_gemm_f32` + the add / GLU kernel of
`test/epicheck.cpp`; information only: the GPU also held an idle llama-server):

| N × K → M | fused | f32 kernel + add / GLU kernel |
|---|---|---|
| 2048 × 6144 → 5120, + C | 0.494 ms | 0.500 + 0.162 = 0.662 ms (−25 %) |
| 2048 × 17408 → 5120, + C | 1.458 ms | 1.465 + 0.158 = 1.622 ms (−10 %) |
| 2048 × 5120 → 2 × 17408, GLU | 3.210 ms | 3.019 + 0.707 = 3.725 ms (−14 %) |

The add kernel reads C two batches of four stores ahead, so its loads overlap the stores; the GLU's silu costs about 0.19 ms over
the plain f32 epilogue at this shape, less than the separate kernel's pass over twice the output.

## The fp8 GEMM with a GeGLU (2026-12-25)

`tools/mkv1.py --frag --glu --gelu` (`frank_v2_geglu`): `frank_v2_glu` with `gelu(gate) · up`, `gelu(x) = 0.5 x (1 + tanhf(sqrt(2/pi) x
(1 + 0.044715 x²)))`, for llama.cpp's Gemma FFNs. The epilogue has the ROCm device library's `tanhf` (the same arithmetic in ROCm 10.0
and 10.2) without its branches: both ranges computed, one selected, 31 instructions a value against 28 for SiLU. `test/gelucheck.cpp`:
all 2^32 gate values and random GEMMs bit-identical to v2 followed by a GLU kernel with the compiler's GELU. In llama.cpp (Gemma 4 12B,
K 3840 + 128, F 15360, batches of 2048) the whole prefill is 2-4 % faster than with the GLU as a kernel of its own.

## The GLU output as f16 (2026-12-28)

`tools/mkv1.py --frag --glu --act16` and `--glu --gelu --act16` (`frank_v2_glu16`, `frank_v2_geglu16`): the two GLU kernels for a caller that converts
the GLU output to fp8 for its next GEMM (the down projection) and needs no more than that from it: 2 bytes a value written and read instead of 4. The main
loop is the same; the epilogue has 7 more instructions a value and one conversion, and stores half as much.

- f16 and not bf16: `gfx1201` converts f32 to f16 and back in one instruction and has no f32 → bf16 conversion, and f16 keeps 11 significant bits against 8.
- Rounded to odd, so that the caller's second rounding, to fp8, gives what one rounding of the f32 value would have given (S. Boldo, G. Melquiond, see the
  README's references).
- Divided by 8, always: f16 ends at 65504 and a GLU's product has no bound. The largest activations seen in five models are below 3,600, so a fixed factor
  leaves ample room without a check per batch. Its price is at the bottom: values next to 0 become f16 subnormals. In a prefill of Qwen3.8-27B 0.015 % of the
  fp8 values made from the f16 activations differ (0.0004 % without the factor).

In llama.cpp, with the other kernels that make fp8 activations (norms and gates) writing f16 as well, the whole prefill of Qwen3.8-27B (UD-Q4_K_XL) is
1.1 / 0.7 % faster at 2K / 8K tokens on one R9700 at 240 W and 1.0 / 0.9 % on another at 210 W. Less than the kernels save on their own: at the power limit
the GEMMs' clock falls a little when the rest gets shorter.
