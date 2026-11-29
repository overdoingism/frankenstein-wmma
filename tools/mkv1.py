#!/usr/bin/env python3
# mkv1.py IN.s OUT.s: kernel v1 -- the main loop of kernels/ref626/frank626.s (hipBLASLt's MT128x128x64 fp8 TN kernel in our argument
# layout, docs/ABI.md) rebuilt without LDS: A is read from global memory straight into VGPRs exactly the way B already is, so the
# main loop has no LDS store, no LDS load and no barrier (docs/DESIGN-v1.md).
#
# What stays as in the input: everything before the first prefetch (argument load, workgroup mapping, StaggerU, SRDs), the
# tail loop for K % 64 != 0 (it still goes through LDS) and the epilogue.  What changes:
#   - one VGPR (164, unused in the input) holds A's per-lane read offset: row 4*(lane%16) + 64*(wave%2) + j, K bytes (lane/16)*16
#     + {0, 32} -- B's map with A's wave half; B's scalar offsets are reused for A (both strides are K in our layout);
#   - the prefetch of the first K block (64 bytes of K) loads A and B into ring slots instead of A into LDS;
#   - the main loop: per operand three 16-VGPR slots (one slot = one half of a K block = k-steps 0-1 or 2-3 of the WMMAs); the loop
#     body covers three K blocks (6 halves, so each slot index is static); at the start of each half: wait for its 8 loads, issue
#     the 8 loads of the half two ahead (into the slot just finished), then its 32 WMMAs; the SRD advance (with Tensile's StaggerU
#     wrap test) and the loop counter at the same points of the K blocks as in the input, so every K block is read from the same
#     address;
#   - the last K block without loads (three variants, one per ring position), then the input's tail loop / epilogue.
# Every accumulator sees its K steps in the same order as in the input (k-steps 0, 1, 2, 3 of each K block, K blocks in StaggerU
# order) and the same WMMA instruction, so the result is bit-identical to the input kernel.  Expert scheduling mode as in the input,
# with its wait after every 16 WMMAs (each K step reuses the 16 accumulators).
# Written by Claude (AI), 2026-11-28.
# Options: --bankfix: A slots at 132 / 148 / 164 and the offset at 180, so that every A slot is in VGPR bank 0 and every B slot in
# bank 2 (as the input's A / B registers; v1 as first written had A slot 2 at 166, bank 2 like B); --diag-arow0 (diagnostic only,
# WRONG results): A's lane offset without the row term, so the 16 lanes of a load read one row instead of 16; --diag-brow0: the
# same for B (diagnostic, WRONG results): with both, an upper bound for fully coalesced loads; --frag (v2, implies --bankfix): A
# and B in the fragment layout (docs/ABI.md, "frag64"): per 64-row group and 64-byte K block 4 KB, the 8 loads (half h, row j) of
# a wave read 512 consecutive bytes each, lane l the 16 bytes at (4h + j) * 512 + 16 l; K blocks 4 KB apart; requires K % 64 == 0
# (no tail loop), M and the B buffer padded to multiples of 64 rows (the bounds are rounded up).
# v2 also relaxes the wait between two K steps (added 2026-11-29): s_wait_alu depctr_va_vdst(0) before a WMMA that reads the
# accumulators of the step before becomes depctr_va_vdst(15), so the next step's WMMA j waits for the step before's WMMA j only
# (WMMAs of one pipeline complete in order; the dependent latency is 8 cycles, test/wmmalat.cpp, the next step's WMMA j comes 15
# WMMAs later).  Same instructions and order, bit-identical; +0.2-0.3 % in a real prefill (docs/NOTES.md).  --dep0 keeps the
# wait for all 16 (v2 as first written).
import re, sys
args = [x for x in sys.argv[1:] if not x.startswith("--")]
opts = {x for x in sys.argv[1:] if x.startswith("--")}
src = open(args[0]).read().split("\n")
out = args[1]
KA = "s[sgprSrdA:sgprSrdA+3]"; KB = "s[sgprSrdB:sgprSrdB+3]"
FRAG = "--frag" in opts
if FRAG: opts.add("--bankfix")
SA = [132, 148, 164] if "--bankfix" in opts else [132, 148, 166]   # A ring slots (old ValuA X0..X3 = 132..163, G2LA = 166..181)
SB = [182, 198, 214]          # B ring slots (old G2LB / G2LB2 = 182..245)
VAD = 180 if "--bankfix" in opts else 164                          # A's direct read offset (free in the input)
VBD = 181                                                          # B's read offset in the fragment layout
SOFF = [["null", "s[sgprScalarGlobalReadOffsetB+0]", "s[sgprScalarGlobalReadOffsetB+1]", "s[sgprScalarGlobalReadOffsetB+2]"],
        ["s[sgprScalarGlobalReadOffsetB+3]", "s[sgprScalarGlobalReadOffsetB+4]", "s[sgprScalarGlobalReadOffsetB+5]",
         "s[sgprScalarGlobalReadOffsetB+6]"]]


def find(pred, start=0):
    return next(i for i in range(start, len(src)) if pred(src[i]))


def loads(half, sa, sb):
    """the 8 b128 loads of one half (0: K bytes 0..31 of the block, 1: 32..63) into A slot sa and B slot sb"""
    r = []
    for j in range(4):
        if FRAG:
            o = (4 * half + j) * 512
            r.append(f"buffer_load_b128 v[{sa + 4 * j}:{sa + 4 * j + 3}], v[{VAD}], {KA}, null offen offset:{o} scope:SCOPE_CU th:TH_LOAD_RT")
            r.append(f"buffer_load_b128 v[{sb + 4 * j}:{sb + 4 * j + 3}], v[{VBD}], {KB}, null offen offset:{o} scope:SCOPE_CU th:TH_LOAD_RT")
            continue
        r.append(f"buffer_load_b128 v[{sa + 4 * j}:{sa + 4 * j + 3}], v[{VAD}], {KA}, {SOFF[half][j]} offen offset:0 scope:SCOPE_CU th:TH_LOAD_RT")
        r.append(f"buffer_load_b128 v[{sb + 4 * j}:{sb + 4 * j + 3}], v[vgprGlobalReadOffsetB+0], {KB}, {SOFF[half][j]} offen offset:0 scope:SCOPE_CU th:TH_LOAD_RT")
    return r


def wmmas(sa, sb):
    """the 32 WMMAs of one half: k-step kk = 0, 1; within a k-step B sub-tile j outer, A sub-tile i inner (as the input)"""
    r = []
    for kk in range(2):
        for j in range(4):
            for i in range(4):
                acc = 8 * (i + 4 * j)
                r.append(f"v_wmma_f32_16x16x16_fp8_fp8 v[vgprValuC+{acc}:vgprValuC+{acc}+7], v[{sb + 4 * j + 2 * kk}:{sb + 4 * j + 2 * kk + 1}], "
                         f"v[{sa + 4 * i + 2 * kk}:{sa + 4 * i + 2 * kk + 1}], v[vgprValuC+{acc}:vgprValuC+{acc}+7]")
        r.append("s_wait_alu depctr_va_vdst(0)")    # the next K step reads these accumulators
    return r


# ---- the input's pieces we reuse
a_loop = src.index("label_LoopBeginL:")
b_first_half = find(lambda l: l.startswith("s_cbranch_scc1 label_LoopEndL_oddexit"), a_loop)
# the SRD advance of the first half (SALU only, in order): from its first StaggerU test to B's buffer-limit select
i0 = find(lambda l: l.startswith("s_cmp_eq_u32 s[sgprLoopCounterL], s[sgprStaggerUIter]"), a_loop)
i1 = find(lambda l: l.startswith("s_cselect_b32 s[sgprSrdB+2], s[sgprShadowLimitB+0], BufferLimit"), i0)
assert i1 < b_first_half
SRD = [l for l in src[i0:i1 + 1] if l.startswith(("s_cmp", "s_cselect", "s_add", "s_addc", "s_sub", "s_subb", "s_delay_alu"))]
assert sum(l.startswith("s_cselect_b32 s[sgprSrdA+2]") for l in SRD) == 1 and sum(l.startswith("s_cselect_b32 s[sgprSrdB+2]") for l in SRD) == 1

# ---- the new loop, its exits and the last K block
body = [".align 16", "label_LoopBeginL:"]
for p in range(3):                       # K block position in the ring period
    for half in range(2):
        cur = (2 * p + half) % 3; nxt = (2 * p + half + 2) % 3
        body.append(f"// FRANK v1: K block {p}, half {half}: compute slot {cur}, load the half two ahead into slot {nxt}")
        body.append("s_wait_loadcnt 8")
        ld = loads(half, SA[nxt], SB[nxt]); wm = wmmas(SA[cur], SB[cur])
        for k, w in enumerate(wm):
            body.append(w)
            if k < len(ld): body.append(ld[k])
            if half == 1 and k == len(ld): body += SRD      # advance the SRDs once this block's loads are issued
    body += ["s_sub_u32 s[sgprLoopCounterL], s[sgprLoopCounterL], 1", "s_delay_alu instid0(SALU_CYCLE_1)",
             "s_cmp_eq_i32 s[sgprLoopCounterL], 0x1"]
    if p < 2:
        body.append(f"s_cbranch_scc1 label_frank_nll_{p + 1}")
    else:
        body += ["s_cbranch_scc0 label_LoopBeginL", "s_branch label_frank_nll_0"]
for p in range(3):                       # the last K block, no loads: its halves are in slots (2p) % 3 and (2p + 1) % 3
    body += [f"label_frank_nll_{p}:", "s_setreg_IMM32_b32 hwreg(26,0,2), 0", "s_wait_loadcnt 8"]
    body += wmmas(SA[(2 * p) % 3], SB[(2 * p) % 3])
    body += ["s_wait_loadcnt 0"] + wmmas(SA[(2 * p + 1) % 3], SB[(2 * p + 1) % 3])
    body.append("s_branch label_frank_nll_end")
body.append("label_frank_nll_end:")

# ---- splice: replace the input's loop .. last-iteration code, keep its .set directives
z = src.index("label_toPGR1end_OrdNLL:")
sets = [l for l in src[a_loop:z] if l.startswith(".set")]
align_before = src[a_loop - 1] == ".align 16"
new = src[:a_loop - (1 if align_before else 0)] + body + sets + src[z:]

# ---- prologue: A's direct offset after A's own offset
k = find(lambda l: l.startswith("v_add_nc_u32 v[vgprGlobalReadOffsetA+0+0], 0x10, v[vgprGlobalReadOffsetA+0+0]"))
new_k = new.index(src[k])
if "--diag-brow0" in opts:   # B's lane offset without the row term (diagnostic)
    kb = next(i for i, l in enumerate(new) if l.startswith("v_add_nc_u32 v[vgprGlobalReadOffsetB+0+0], 0x10, v[vgprGlobalReadOffsetB+0+0]"))
    new[kb:kb + 1] = ["v_mov_b32 v[vgprGlobalReadOffsetB+0+0], v[3]", new[kb]]   # v3 = B's K-byte offset, v2 * stride dropped
new[new_k + 1:new_k + 1] = [
    "// FRANK v1: A read straight into VGPRs, B's lane map with A's wave half: row 4*(lane%16) + 64*(wave%2), K (lane/16)*16",
    "v_and_b32 v6, 15, v[vgprSerial]", "v_lshlrev_b32 v6, 2, v6", "v_bfe_u32 v7, v[vgprSerial], 5, 1", "v_lshl_add_u32 v6, v7, 6, v6",
    "v_bfe_u32 v7, v[vgprSerial], 4, 1", "v_lshlrev_b32 v7, 4, v7",
    "v_mov_b32 v6, 0" if "--diag-arow0" in opts else "v_mul_lo_u32 v6, s[sgprStrideA0I], v6",
    f"v_add3_u32 v[{VAD}], v6, v7, 0x10"]
# ---- prologue: the first K block's loads into slots 0 (half 0) and 1 (half 1)
p0 = next(i for i, l in enumerate(new) if l.startswith("buffer_load_b128 v[vgprG2LA+0:vgprG2LA+0+3]"))
p1 = next(i for i in range(p0, len(new)) if new[i].startswith("buffer_load_b128 v[vgprG2LB+28:vgprG2LB+28+3]"))
assert all(l.startswith("buffer_load_b128") for l in new[p0:p1 + 1]) and p1 - p0 == 11
new[p0:p1 + 1] = ["// FRANK v1: the first K block straight into ring slots 0 and 1"] + loads(0, SA[0], SB[0]) + loads(1, SA[1], SB[1])
# ---- prologue: drop the first LDS fill (stores, barrier, loads) before label_openLoopL
q0 = next(i for i, l in enumerate(new) if l.startswith("label_NoBranch_"))
q1 = new.index("label_openLoopL:")
fill = new[q0 + 1:q1]
assert all(l.startswith(("s_wait_loadcnt", "ds_store_b128", "s_wait_dscnt", "s_barrier", "ds_load_b128")) for l in fill), fill
new[q0 + 1:q1] = []
# ---- a single K block goes straight to the last-block code in slots 0 / 1
j = new.index("label_openLoopL:")
assert new[j + 2] == "s_cbranch_scc1 label_LoopEndL"
new[j + 2] = "s_cbranch_scc1 label_frank_nll_0"
# ---- v2 (fragment layout): the lane offsets, the K-block step 4096, the bounds of A / B rounded up to 64 rows
if FRAG:
    k = next(i for i, l in enumerate(new) if l.startswith(f"v_add3_u32 v[{VAD}], v6, v7, 0x10"))
    new[k + 1:k + 1] = [
        "// FRANK v2: fragment layout -- 64*K bytes per 64-row group, lane l at 16*l (+ the 8 loads' immediate offsets)",
        "v_and_b32 v7, 31, v[vgprSerial]", "v_lshlrev_b32 v7, 4, v7",
        "v_bfe_u32 v6, v[vgprSerial], 5, 1", "v_mul_lo_u32 v6, s[sgprStrideA0I], v6", "v_lshlrev_b32 v6, 6, v6",
        f"v_add3_u32 v[{VAD}], v6, v7, 0x10",
        "v_bfe_u32 v6, v[vgprSerial], 6, 1", "v_mul_lo_u32 v6, s[sgprStrideB1J], v6", "v_lshlrev_b32 v6, 6, v6",
        f"v_add3_u32 v[{VBD}], v6, v7, 0x10"]
    for x in "AB":
        k = new.index(f"s_mov_b32 s[sgprGlobalReadIncs{x}+0], 64")
        new[k] = f"s_mov_b32 s[sgprGlobalReadIncs{x}+0], 4096            // FRANK v2: a K block is 4 KB of a 64-row group"
    for size in ("SizeI", "SizeJ"):
        k = new.index(f"s_sub_u32 s16, s[sgpr{size}], 1")
        new[k:k + 1] = [f"s_add_u32 s16, s[sgpr{size}], 63", "s_and_b32 s16, s16, 0xffffffc0", "s_sub_u32 s16, s16, 1"]
# ---- v2: the wait between two K steps for the oldest WMMA only (see the header; --dep0 keeps the full wait)
if FRAG and "--dep0" not in opts:
    def next_instr(j):   # the next instruction (skips comments, blank lines and load waits)
        while j < len(new):
            t = new[j].strip()
            if t and not t.startswith("//") and not t.startswith("s_wait_loadcnt"): return t
            j += 1
        return ""
    n_dep = 0
    for i, l in enumerate(new):
        if l.strip().startswith("s_wait_alu depctr_va_vdst(0)") and next_instr(i + 1).startswith("v_wmma"):
            new[i] = l.replace("depctr_va_vdst(0)", "depctr_va_vdst(15)"); n_dep += 1
    assert n_dep == 18, n_dep
# ---- register name for the offset
new[new.index(".set vgprSerial, 246") + 1:new.index(".set vgprSerial, 246") + 1] = [f".set vgprGlobalReadOffsetAD, {VAD}"]
open(out, "w").write("\n".join(new))
print(f"{out}: main loop {sum(l.startswith('v_wmma') for l in body)} WMMAs in the new loop + last blocks, "
      f"{sum(l.startswith('buffer_load') for l in body)} loads, {sum(l.startswith(('ds_', 's_barrier')) for l in body)} LDS / barrier ops")
