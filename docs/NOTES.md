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
