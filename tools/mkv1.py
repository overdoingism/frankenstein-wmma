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
# --glu (with --frag; added 2026-11-29): the gate and up projections of a SwiGLU FFN as one GEMM whose weight rows come in groups of
# four (4q, 4q + 1: gate channels 2q, 2q + 1; 4q + 2, 4q + 3: up channels 2q, 2q + 1 -- the same lane holds all four of a token),
# M = 2F; the epilogue computes D as before, then silu(gate) * up with the instructions the HIP compiler emits for ggml-cuda's
# op_silu (x / (1 + expf(-x))) and writes the F-channel GLU output (row-major, token stride F) where D would go, and folds each
# channel's max |value| into the u32 array at the C argument (atomic max of the float bits).  Bit-identical to the two GEMMs and
# ggml-cuda's GLU kernel.  M % 128 == 0 (F % 64 == 0); any N (a partial last token tile: its stores beyond N are dropped by the
# buffer's size, its values left out of the channel amax); beta 0.
# --gelu (with --glu; added 2026-12-25): the same for a GeGLU FFN: gelu(gate) * up with ggml-cuda's op_gelu, 0.5 x (1 + tanhf(sqrt(2/pi) x
# (1 + 0.044715 x x))).  tanhf is the ROCm device library's (the same arithmetic in ROCm 10.0 and 10.2) without its branches: both of its
# ranges are computed and one is selected, |a| is capped at 50 (tanhf is 1 from about 9 on) in place of its overflow tests, and the
# factor 2 of exp(2 |a|) sits in the constants (exact).  test/gelucheck.cpp compares it with the library's for every float.
# --act16 (with --glu, also with --gelu; added 2026-12-28): the GLU output as f16 instead of f32: value / 8, clamped to +-65504 (+-524032 of
# the output), rounded to odd (cut after 11 significant bits, the last one set when anything was cut), N dense rows of F two-byte values.
# The channel amax stays that of the f32 output.  The arguments and the launch are the same (docs/ABI.md, "fp8 GEMM with a GLU").
# v2 also drops the wait between the two K steps of one half-block (added 2026-11-29, corrected 2026-12-02): there
# s_wait_alu depctr_va_vdst(0) before the WMMAs that read the accumulators of the step before becomes depctr_va_vdst(15), which
# is no wait at all (15 is the field's no-wait value).  That is safe because in the kernel's expert scheduling mode (SCHED_MODE
# DEP_MODE 2) the hardware still stalls a WMMA whose C operand an earlier WMMA is writing.  What the hardware does NOT check in
# that mode is a load overwriting a VGPR that an unfinished WMMA reads as A or B: the wait before a half-block's WMMAs is what keeps
# that half's loads (into the ring slot the half before read) from overwriting operands still in use, so those 6 waits stay
# depctr_va_vdst(0).  The 2026-11-29 version relaxed them too (18 waits): occasional wrong sums in a real prefill, timing-dependent
# (a small M with few waves per SIMD showed it; a lone kernel, as in test/extcheck.cpp, did not); 14, 12 or 8 there were not
# enough either.  Same instructions and order, bit-identical; the 11-29 measurement of the 18 relaxed waits was +0.2-0.3 % in a
# real prefill (docs/NOTES.md).  --dep0 keeps every wait (v2 as first written).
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
# ---- v2: no wait between the two K steps of one half-block (see the header; --dep0 keeps every wait).  Only where the next
# instruction is the WMMA itself: a wait followed by a load wait starts a half-block, whose loads overwrite the slot the half before
# read -- that wait stays depctr_va_vdst(0) (6 of them).
if FRAG and "--dep0" not in opts:
    def next_instr(j):   # the next instruction (skips comments and blank lines)
        while j < len(new):
            t = new[j].strip()
            if t and not t.startswith("//"): return t
            j += 1
        return ""
    n_dep = n_kept = 0
    for i, l in enumerate(new):
        if not l.strip().startswith("s_wait_alu depctr_va_vdst(0)"): continue
        t = next_instr(i + 1)
        if t.startswith("v_wmma"):
            new[i] = l.replace("depctr_va_vdst(0)", "depctr_va_vdst(15)"); n_dep += 1
        elif t.startswith("s_wait_loadcnt"):
            j = i + 1   # a half-block boundary: kept if a WMMA follows its load wait
            while j < len(new) and (not new[j].strip() or new[j].strip().startswith(("//", "s_wait_loadcnt"))): j += 1
            n_kept += j < len(new) and new[j].strip().startswith("v_wmma")
    assert (n_dep, n_kept) == (12, 6), (n_dep, n_kept)
# ---- --glu (v2 only): the gate / up GEMM with the SwiGLU and its channel amax in the epilogue (see the header)
if "--glu" in opts:
    assert FRAG, "--glu needs --frag"
    SILU = [   # x / (1 + expf(-x)) as the HIP compiler emits it at -O3 for gfx1201 (ggml-cuda's op_silu): {X} in, {O} out, t0..t4 temps
        "v_mul_f32 {O}, 0xbfb8aa3b, {X}", "v_cmp_nlt_f32 vcc_lo, 0x42ce8ed0, {X}", "v_fma_f32 {t0}, 0xbfb8aa3b, {X}, -{O}",
        "v_rndne_f32 {t1}, {O}", "v_fmamk_f32 {t0}, {X}, 0xb2a5705f, {t0}", "v_sub_f32 {O}, {O}, {t1}", "v_add_f32 {O}, {O}, {t0}",
        "v_cvt_i32_f32 {t0}, {t1}", "v_exp_f32 {O}, {O}", "v_ldexp_f32 {O}, {O}, {t0}", "s_wait_alu depctr_va_vcc(0)",
        "v_cndmask_b32 {O}, 0, {O}, vcc_lo", "v_cmp_ngt_f32 vcc_lo, 0xc2b17218, {X}", "s_wait_alu depctr_va_vcc(0)",
        "v_cndmask_b32 {O}, 0x7f800000, {O}, vcc_lo", "v_add_f32 {O}, 1.0, {O}", "v_div_scale_f32 {t0}, null, {O}, {O}, {X}",
        "v_div_scale_f32 {t3}, vcc_lo, {X}, {O}, {X}", "v_rcp_f32 {t1}, {t0}", "v_fma_f32 {t2}, -{t0}, {t1}, 1.0",
        "v_fmac_f32 {t1}, {t2}, {t1}", "v_mul_f32 {t2}, {t3}, {t1}", "v_fma_f32 {t4}, -{t0}, {t2}, {t3}", "v_fmac_f32 {t2}, {t4}, {t1}",
        "v_fma_f32 {t0}, -{t0}, {t2}, {t3}", "s_wait_alu depctr_va_vcc(0)", "v_div_fmas_f32 {t0}, {t0}, {t1}, {t2}",
        "v_div_fixup_f32 {O}, {t0}, {O}, {X}"]
    GELU = "--gelu" in opts
    # --act16 (the header above): byte offsets and sizes are half of the f32 output's: D's (4 bytes, 2F rows a token) / 4 instead of / 2
    ACT16 = "--act16" in opts
    if GELU:   # 0.5 x (1 + tanhf(a)), a = t0; s88 = 0xbbbac73d
        SILU = [
            "v_mul_f32 {t0}, 0x3d372713, {X}", "v_mul_f32 {O}, 0x3f4c422a, {X}", "v_fma_f32 {t0}, {X}, {t0}, 1.0", "v_mul_f32 {t0}, {O}, {t0}",
            # |a| >= 0.625: 1 - 2 / (1 + exp(2 |a|)) in t2
            "v_min_num_f32 {t1}, 0x42480000, |{t0}|", "v_mul_f32 {t2}, 0x4038aa3b, {t1}", "v_rndne_f32 {t3}, {t2}",
            "v_fma_f32 {t4}, {t1}, 0x4038aa3b, -{t2}", "v_sub_f32 {t2}, {t2}, {t3}", "v_fmamk_f32 {t4}, {t1}, 0x3325705f, {t4}",
            "v_cvt_i32_f32 {t3}, {t3}", "v_add_f32 {t2}, {t2}, {t4}", "v_exp_f32 {t2}, {t2}", "v_ldexp_f32 {t2}, {t2}, {t3}",
            "v_add_f32 {t2}, 1.0, {t2}", "v_mul_f32 {t3}, {t0}, {t0}", "v_rcp_f32 {t2}, {t2}",
            # below: |a| + a^2 (|a| p(a^2)) in t3
            "v_fmaak_f32 {t4}, s88, {t3}, 0x3ca908c9", "v_fmaak_f32 {t4}, {t3}, {t4}, 0xbd5c1c4e", "v_fmaak_f32 {t4}, {t3}, {t4}, 0x3e088382",
            "v_fmaak_f32 {t4}, {t3}, {t4}, 0xbeaaaa99", "v_mul_f32 {t4}, |{t0}|, {t4}", "v_fma_f32 {t2}, {t2}, -2.0, 1.0",
            "v_fma_f32 {t3}, {t3}, {t4}, |{t0}|", "v_cmp_nlt_f32 vcc_lo, |{t0}|, 0x3f200000", "s_wait_alu depctr_va_vcc(0)",
            "v_cndmask_b32 {t2}, {t3}, {t2}, vcc_lo", "v_bfi_b32 {t2}, 0x7fffffff, {t2}, {t0}", "v_mul_f32 {O}, 0.5, {X}",
            "v_add_f32 {t2}, 1.0, {t2}", "v_mul_f32 {O}, {O}, {t2}"]
    TMP = dict(t0="v190", t1="v191", t2="v192", t3="v193", t4="v194")
    k = new.index("s_load_b32 s45, s[sgprKernArgAddress:sgprKernArgAddress+1], 60                      // beta")
    new[k + 1:k + 1] = ["s_load_b64 s[80:81], s[sgprKernArgAddress:sgprKernArgAddress+1], 8                   // FRANK glu: the channel amax (C slot)"]
    for i, l in enumerate(new):
        if l.strip() == ".amdhsa_next_free_sgpr 80 // sgprs":
            new[i] = l.replace("80", "96" if GELU else "88")
    # the full-tile path is the only one: the host takes M % 128 == 0 and beta 0 (GSU is 1 in this argument layout); a partial
    # last token tile goes through it too (the output's size drops its stores beyond N, the amax leaves those tokens out)
    for lab in ("label_GW_B0_FD0_VW4_GSU1_Else", "label_GW_B0_FD0_VW4_GSU1_Then"):
        k = new.index(f"s_cbranch_scc1 {lab}")
        new[k] = f"// FRANK glu: no edge tiles (was s_cbranch_scc1 {lab})"
    a = new.index("label_GW_B0_FD0_VW4_GSU1_NonEdge:")
    b = new.index("label_GW_B0_FD0_VW4_GSU1_NonEdgeEnd:")
    reg = new[a:b]
    out_r = []
    n_st = n_adv = 0
    seen_off = False
    for l in reg:
        if l.startswith("v_add_lshl_u32 v141, v135, v132, 2") and not seen_off:
            seen_off = True
            out_r += [l, "// FRANK glu: GLU output (F = M / 2 channels, rows 4q + 0, 1 gate and 4q + 2, 3 up of channels 2q, 2q + 1):",
                      "// element (token, 2q) at byte (token F + 2q) 4 = D's / 2; the SRD's base goes back to the output's start (D's",
                      "// wg1 tile offset 128 wg1 StrideD1 4 off), its size N F 4 (a partial last tile's stores beyond N are dropped), the",
                      "// lane offset v184 carries the tile and moves a token (StrideD1 2) a store; v199: the store's token (amax only below N)",
                      f"v_lshrrev_b32 v184, {2 if ACT16 else 1}, v141", "v_mov_b32 v200, 0", "v_mov_b32 v201, 0", "v_mov_b32 v199, v133",
                      "s_mul_i32 s82, s[sgprWorkGroup1], s[sgprStrideD1J]", "s_mul_hi_u32 s83, s[sgprWorkGroup1], s[sgprStrideD1J]",
                      "s_lshl_b64 s[84:85], s[82:83], 9", "s_sub_u32 s[sgprSrdD+0], s[sgprSrdD+0], s84",
                      "s_subb_u32 s[sgprSrdD+1], s[sgprSrdD+1], s85", f"s_lshl_b32 s82, s82, {7 if ACT16 else 8}", "v_add_nc_u32 v184, s82, v184",
                      "s_mul_i32 s82, s[sgprSizeJ], s[sgprStrideD1J]", f"s_lshl_b32 s[sgprSrdD+2], s82, {0 if ACT16 else 1}"]
            if GELU: out_r += ["s_mov_b32 s88, 0xbbbac73d                                 // FRANK gelu: tanh's highest coefficient",
                               "s_wait_alu depctr_sa_sdst(0)"]
            continue
        if l.startswith("s_lshl_b32 s8, s[sgprStrideD1J], 2"):
            out_r += [f"s_lshl_b32 s8, s[sgprStrideD1J], {0 if ACT16 else 1}                        // FRANK glu: a token of the GLU output",
                      "v_add_nc_u32 v184, s8, v184", "v_add_nc_u32 v199, 1, v199"]
            n_adv += 1
            continue
        if l.startswith("s_add_u32 s[sgprSrdD+0], s[sgprSrdD+0], s8") or l.startswith("s_addc_u32 s[sgprSrdD+1], s[sgprSrdD+1], 0"):
            continue   # FRANK glu: the base stays, the lane offset moves
        m = re.match(r"buffer_store_b128 v\[(\d+):(\d+)\], v141, s\[sgprSrdD:sgprSrdD\+3\], null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT", l)
        if m:
            x = int(m.group(1)); o0, o1 = (186, 187) if n_st % 2 == 0 else (188, 189)
            act = "gelu" if GELU else "silu"
            out_r.append(f"// FRANK glu: {act}(v{x}) * v{x + 2}, {act}(v{x + 1}) * v{x + 3}")
            for X, O, U in ((f"v{x}", f"v{o0}", f"v{x + 2}"), (f"v{x + 1}", f"v{o1}", f"v{x + 3}")):
                out_r += [t.format(X=X, O=O, **TMP) for t in SILU]
                out_r.append(f"v_mul_f32 {O}, {U}, {O}")
            out_r += ["v_cmp_gt_u32 vcc_lo, s[sgprSizeJ], v199", "s_wait_alu depctr_va_vcc(0)",
                      f"v_cndmask_b32 v196, 0, v{o0}, vcc_lo", f"v_cndmask_b32 v197, 0, v{o1}, vcc_lo",
                      "v_max_num_f32 v200, v200, |v196|", "v_max_num_f32 v201, v201, |v197|"]
            if ACT16:
                for o in (o0, o1):
                    out_r += [f"v_mul_f32 v{o}, 0x3e000000, v{o}", f"v_max_num_f32 v{o}, 0xc77fe000, v{o}", f"v_min_num_f32 v{o}, 0x477fe000, v{o}", f"v_and_b32 v190, 0x1fff, v{o}",
                              "v_add_nc_u32 v190, 0x1fff, v190", f"v_and_or_b32 v{o}, v190, 0x2000, v{o}", f"v_and_b32 v{o}, 0xffffe000, v{o}"]
                out_r += [f"v_cvt_f16_f32 v{o0}.l, v{o0}", f"v_cvt_f16_f32 v{o0}.h, v{o1}",
                          f"buffer_store_b32 v{o0}, v184, s[sgprSrdD:sgprSrdD+3], null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT"]
            else:
                out_r.append(f"buffer_store_b64 v[{o0}:{o1}], v184, s[sgprSrdD:sgprSrdD+3], null offen offset:0 scope:SCOPE_CU th:TH_STORE_RT")
            n_st += 1
            continue
        if l.strip() == "s_branch label_GW_End_1" and n_st == 32:
            out_r += ["// FRANK glu: the channel amax -- lanes l and l + 16 hold the same channels; lanes 0..15 fold them in",
                      "s_mov_b32 s82, 0x76543210", "s_mov_b32 s83, 0xfedcba98",
                      "v_permlanex16_b32 v196, v200, s82, s83", "v_permlanex16_b32 v197, v201, s82, s83",
                      "v_max_num_f32 v200, v200, v196", "v_max_num_f32 v201, v201, v197",
                      "v_lshlrev_b32 v198, 1, v132                                // channel 2q (= row 4q / 2) in bytes",
                      "s_wait_kmcnt 0", "s_mov_b64 s[84:85], s[80:81]", "s_mov_b32 s86, BufferOOB", "s_mov_b32 s87, Srd127_96",
                      "s_mov_b32 s82, exec_lo", "s_mov_b32 exec_lo, 0xffff",
                      "buffer_atomic_max_u32 v200, v198, s[84:87], null offen offset:0",
                      "buffer_atomic_max_u32 v201, v198, s[84:87], null offen offset:4",
                      "s_mov_b32 exec_lo, s82", l]
            continue
        out_r.append(l)
    assert seen_off and n_st == 32 and n_adv == 31, (seen_off, n_st, n_adv)
    new[a:b] = out_r
# ---- register name for the offset
new[new.index(".set vgprSerial, 246") + 1:new.index(".set vgprSerial, 246") + 1] = [f".set vgprGlobalReadOffsetAD, {VAD}"]
open(out, "w").write("\n".join(new))
print(f"{out}: main loop {sum(l.startswith('v_wmma') for l in body)} WMMAs in the new loop + last blocks, "
      f"{sum(l.startswith('buffer_load') for l in body)} loads, {sum(l.startswith(('ds_', 's_barrier')) for l in body)} LDS / barrier ops")
