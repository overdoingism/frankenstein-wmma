# v1: the main loop without LDS

Written by Claude (AI), 2026-11-28. Generator: `tools/mkv1.py`; input `kernels/ref626/frank626.s`.

## Why

On gfx1201 at its power limit, the reference kernel issues a WMMA every ~8.6 SIMD cycles (the issue limit is 8), at any clock.
Its speed is set by the clock, and the clock by the energy it spends per operation. With random fp8 data, about 40 % of that
energy goes to everything other than the WMMAs. Removing each class of main-loop instruction from the reference (results wrong,
the WMMA work the same) and measuring the clock at the power limit gives (`docs/NOTES.md`):

| removed from the main loop | speed |
|---|---|
| LDS stores and loads (A's path through LDS) | +11 % |
| A's global loads | +11 % |
| B's global loads | +9 % |
| all of them (WMMAs and loop control only) | +31 % |

v1 removes the first row: A no longer goes global → VGPR → LDS → VGPR, but global → VGPR, exactly like B.

## What changes

The reference: 4 waves in a 2 × 2 arrangement, each wave owns a 64 × 64 output tile (16 accumulators of 16 × 16, 128 VGPRs). Per
64-byte K block, the workgroup loads A's 128 rows into LDS (one load per row piece), each wave reads its 64 rows back; each wave
loads its own 64 B rows straight into VGPRs, double-buffered.

v1, per wave and K block:

- **A straight into VGPRs, B's map**: lane `l` of wave `w` loads rows `4·(l % 16) + 64·(w % 2) + j` (j = 0..3) at K bytes
  `16·(l / 16) + {0, 32}` — the same map as B's (with `w / 2` for B), the same bytes the reference read from LDS. Two waves read
  each A row; the second read mostly hits the near caches.
- **Ring buffers instead of double buffers**: A and B direct, double-buffered, need 64 + 64 VGPRs next to the 128 accumulators —
  over 256. A K block is split in two halves (K bytes 0–31: k-steps 0–1; 32–63: k-steps 2–3), 8 loads per half (4 of A, 4 of B, 16
  VGPRs each), and each operand gets three half-block slots: while half `q` is computed, half `q + 2` is loaded into the slot of
  half `q − 1`. The prefetch distance stays one full K block. The loop body covers three K blocks (six halves) so that every slot
  index is a constant.
- **No LDS store, LDS load or barrier in the main loop.** The waves of a workgroup no longer synchronise.
- Unchanged: the argument load, workgroup mapping (WGM 8), StaggerU (the per-workgroup start of the K loop and its wrap), buffer
  descriptors and their bounds, the SRD advance (same instructions at the same K blocks), the loop counter, the tail loop for
  `K % 64 ≠ 0` (still through LDS), the epilogue, expert scheduling mode with a `s_wait_alu depctr_va_vdst(0)` after every 16
  WMMAs (each K step reuses the 16 accumulators).
- The last K block has no loads; it has three variants, one per ring position, chosen by the loop exit.

## Why the results are bit-identical

Each accumulator receives the same WMMA instructions with the same operand bytes in the same order: k-steps 0, 1, 2, 3 of every K
block, the K blocks in StaggerU order. Only the interleaving of independent accumulators and the source of the operand bytes
(global memory instead of LDS) change. Checked against the reference (`build/extcheck … REFCO=build/frank626.co`) for gate / up
17408 × 2048 × 5248, down 5120 × 2048 × 17536, 5120 × 2048 × 6272, partial `N` (904, 33, 1), partial `M` (1000, 48), `K` = 64 …
384 (every loop exit), `K` = 5264 and 5280 (tail loop) and 300 × 100 × 100, with `beta` 0, `beta` 1 and in-place `C`.

## Register map (VGPRs)

| VGPRs | use |
|---|---|
| 0–127 | accumulators (unchanged) |
| 128–131 | the reference's read offsets / LDS addresses (still used by the tail loop) |
| 132–147, 148–163, 166–181 | A ring slots 0, 1, 2 |
| 164 | A's direct read offset |
| 182–197, 198–213, 214–229 | B ring slots 0, 1, 2 |
| 246, 247 | thread id, ESM flag (unchanged) |
