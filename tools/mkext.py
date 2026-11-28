#!/usr/bin/env python3
# mkext.py IN.s OUT.s [--name frank_fp8_gemm] [--kinfo0 0x22200001] [--kinfo1 0x08010008] [--ref REF.text]
#
# Turns a TensileLite fp8 GEMM kernel (.s from TensileCreateLibrary --keep-build-tmp; problem type
# Cijk_Alik_Bljk_F8SS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs, single GEMM) into a kernel with this repo's argument layout
# (docs/ABI.md): our own 64-byte layout instead of Tensile's 176-byte KernArgs, everything else
# unchanged.  Only the argument loads are rewritten:
#   - the prologue (the 16-byte header, the ArgType switch and the KernArgs loads) -> loads from our layout; Tensile's runtime
#     values hipBLASLt passes for this kernel (gemm count 1, ArgType 0, kernel info0 = StaggerU / GSU, kernel info1 = WGM /
#     WGMXCC, alpha 1, ESMRuntimeSupported 1, zero batch strides) become constants (TENSILE_DB=0x40 prints what hipBLASLt passes);
#   - the epilogue's KernArgs loads (scale A / B / C / D, alpha vector, bias, activation) -> B scale and alpha vector from our
#     layout, the rest 0;
#   - the kernel's name and the metadata's argument list.
# Both rewritten places are padded (a branch over s_nop) so that all following code keeps its address modulo 256 (the kernel
# starts 256-aligned): the main loop and the epilogue's store loops sit where they sit in hipBLASLt's binary.  With --ref (the
# .text of hipBLASLt's kernel, e.g. llvm-objcopy -O binary --only-section=.text) the script assembles the result and checks that
# every 4-byte word outside the two rewritten places equals the reference after the shift (prints the shifts and the check).
#
# Our layout (docs/ABI.md): D f32* 0, C f32* 8 (= D when beta is 0), A fp8* 16 (weights [M][K]), B fp8* 24
# (activations [N][K]), alpha vector f32* 32 ([M]), B scale f32* 40 (one value), M u32 48, N u32 52, K u32 56, beta f32 60.
# D[n][m] = alpha_vec[m] * scale_b * sum_k A[m][k] B[n][k] + beta C[n][m].
#
# Written by Claude (AI), 2026-11-28.
import argparse, re, subprocess, sys, os

R10 = os.environ.get("ROCM_PATH", os.path.expanduser("~/rocm10-venv/lib/python3.12/site-packages/_rocm_sdk_devel")) + "/lib/llvm/bin"
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--name", default="frank_fp8_gemm")
ap.add_argument("--kinfo0", default="0x22200001")
ap.add_argument("--kinfo1", default="0x08010008")
ap.add_argument("--ref", default=None)
a = ap.parse_args()

src = open(a.inp).read()
old_name = re.search(r"^\.amdhsa_kernel (\S+)$", src, re.M).group(1)
KA = "s[sgprKernArgAddress:sgprKernArgAddress+1]"

# ---- prologue: from the first header load to label_LoadArgsEnd (exclusive)
p0 = src.index(f"s_load_b32 s20, {KA}, 0\n")
p1 = src.index("label_LoadArgsEnd:\n")
old_pro = src[p0:p1]
for must in ("label_HBMArgs:", "label_Bypass_ArgType3_to_ArgType0_Instance1:", "s_load_b512 s[24:39]"):
    assert must in old_pro, must
new_pro = f"""// FRANK: our argument layout (64 bytes): D 0, C 8, A 16, B 24, alpha vector 32, B scale 40, M 48, N 52, K 56, beta 60
s_load_b256 s[28:35], {KA}, 0                 // D, C, A, B
s_load_b64 s[24:25], {KA}, 48                 // SizesFree0 = M, SizesFree1 = N
s_load_b32 s27, {KA}, 56                      // SizesSum0 = K
s_load_b32 s36, {KA}, 48                      // strideD1 = M
s_load_b32 s38, {KA}, 48                      // strideC1 = M
s_load_b32 s40, {KA}, 56                      // strideA1 = K
s_load_b32 s42, {KA}, 56                      // strideB1 = K
s_load_b32 s45, {KA}, 60                      // beta
s_mov_b32 s26, 1                              // SizesFree2 (batch count)
s_mov_b32 s37, 0                              // batch strides
s_mov_b32 s39, 0
s_mov_b32 s41, 0
s_mov_b32 s43, 0
s_mov_b32 s44, 1.0                            // alpha
s_mov_b32 s47, 1                              // ESMRuntimeSupported
s_mov_b32 s20, 1                              // gemm count
s_mov_b32 s21, 0                              // ArgType 0 (single GEMM, arguments in the kernarg segment)
s_mov_b32 s22, {a.kinfo0}                     // kernel info0 (StaggerU, GSU) as hipBLASLt passes it
s_mov_b32 s[sgprWGM], {a.kinfo1}              // kernel info1 (WGM, WGMXCC) as hipBLASLt passes it
s_mov_b32 s23, 0                              // numWG (read only when WGMXCC > 1)
"""   # no wait here: as in Tensile's own ArgType-0 path, the loaded values are first read after its later s_wait_kmcnt

# ---- epilogue: the KernArgs epilogue-struct loads of the single-GEMM path
e_old = f"s_load_b512 s[48:63], {KA}, 92\ns_load_b32 s64, {KA}, 156\n"
assert src.count(e_old) == 1
e_new = f"""// FRANK: epilogue arguments from our layout
s_mov_b64 s[48:49], 0                         // scale A: none
s_load_b64 s[50:51], {KA}, 40                 // scale B
s_mov_b64 s[52:53], 0                         // scale C: none
s_mov_b64 s[54:55], 0                         // scale D: none
s_load_b64 s[56:57], {KA}, 32                 // alpha vector
s_mov_b64 s[58:59], 0                         // bias: none
s_mov_b64 s[60:61], 0                         // bias type, bias stride
s_mov_b64 s[62:63], 0                         // activation alpha, beta
s_mov_b32 s64, 0                              // activation type: none
"""

# ---- metadata: our arguments
m0 = src.index("    .args:\n"); m1 = src.index("    .group_segment_fixed_size:")
def ptr(n, off, t): return (f"      - .name:            {n}\n        .size:            8\n        .offset:          {off}\n"
                            f"        .value_kind:      global_buffer\n        .value_type:      {t}\n        .address_space:   generic\n")
def val(n, off, t): return (f"      - .name:            {n}\n        .size:            4\n        .offset:          {off}\n"
                            f"        .value_kind:      by_value\n        .value_type:      {t}\n")
new_args = ("    .args:\n" + ptr("D", 0, "f32") + ptr("C", 8, "f32") + ptr("A", 16, "fp8") + ptr("B", 24, "fp8") +
            ptr("AlphaVec", 32, "f32") + ptr("ScaleB", 40, "f32") + val("M", 48, "u32") + val("N", 52, "u32") + val("K", 56, "u32") +
            val("beta", 60, "f32"))


def build(pad_pro, pad_epi):
    def pad(n, tag):
        if n == 0: return ""
        if n == 4: return "s_nop 0                                       // FRANK: alignment padding\n"
        return (f"s_branch label_frank_pad_{tag}                 // FRANK: alignment padding ({n} bytes)\n" + "s_nop 0\n" * ((n - 4) // 4) +
                f"label_frank_pad_{tag}:\n")
    s = src[:p0] + new_pro + pad(pad_pro, "pro") + src[p1:]
    s = s.replace(e_old, e_new + pad(pad_epi, "epi"))
    s = s[:s.index("    .args:\n")] + new_args + s[s.index("    .group_segment_fixed_size:"):]
    s = s.replace(".kernarg_segment_size:       176", ".kernarg_segment_size:       64")
    return s.replace(old_name, a.name)


def asm(text, tag):
    d = os.path.dirname(os.path.abspath(a.out))
    sp, op, tp = f"{d}/.mkext_{tag}.s", f"{d}/.mkext_{tag}.o", f"{d}/.mkext_{tag}.text"
    open(sp, "w").write(text)
    subprocess.run([f"{R10}/clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcode-object-version=4", "-mcpu=gfx1201",
                    "-c", "-o", op, sp], check=True)
    subprocess.run([f"{R10}/llvm-objcopy", "-O", "binary", "--only-section=.text", op, tp], check=True)
    nm = subprocess.run([f"{R10}/llvm-nm", "--defined-only", op], capture_output=True, text=True, check=True).stdout
    labels = {x.split()[2]: int(x.split()[0], 16) for x in nm.splitlines() if len(x.split()) == 3 and x.split()[1] in "tT"}
    b = open(tp, "rb").read()
    for f in (sp, op, tp): os.remove(f)
    return b, labels


orig_b, orig_l = asm(src.replace(old_name, a.name), "orig")
# pad so that the code after each rewritten place keeps its address modulo 256 (the .align 16 directives in between then pad the same)
pp = pe = 0
for it in range(6):
    b, l = asm(build(pp, pe), f"try{it}")
    sh_pro = l["label_LoadArgsEnd"] - orig_l["label_LoadArgsEnd"]
    sh_epi = l["label_LoadExternalEpilogueStructEnd"] - orig_l["label_LoadExternalEpilogueStructEnd"]
    if sh_pro % 256: pp = (pp - sh_pro) % 256; continue
    if sh_epi % 256: pe = (pe - sh_epi) % 256; continue
    break
else:
    sys.exit("could not pad to the reference alignment")
out = build(pp, pe)
open(a.out, "w").write(out)
print(f"{a.out}: kernel {a.name}; prologue padding {pp} bytes -> code after it shifted {sh_pro:+d}; epilogue padding {pe} bytes -> "
      f"code after it shifted {sh_epi:+d}")
if a.ref:
    ref = open(a.ref, "rb").read()
    assert ref == orig_b, "the reference .text differs from this .s assembled unchanged"
    print("reference = this .s assembled unchanged: True")
# every instruction outside the two rewritten places must be the same (branches compared by target label), and every label after
# the prologue must keep its address modulo 256
import difflib
def norm(op):
    dis = subprocess.run([f"{R10}/llvm-objdump", "-d", "--no-show-raw-insn", "--no-leading-addr", op], capture_output=True, text=True,
                         check=True).stdout
    return [re.sub(r"\s*//.*$", "", x).strip() for x in dis.splitlines() if x.startswith("\t") or x.endswith(">:")]
d = os.path.dirname(os.path.abspath(a.out))
for tag, text in (("o", src.replace(old_name, a.name)), ("n", out)):
    open(f"{d}/.mkext_{tag}.s", "w").write(text)
    subprocess.run([f"{R10}/clang", "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcode-object-version=4", "-mcpu=gfx1201",
                    "-c", "-o", f"{d}/.mkext_{tag}.o", f"{d}/.mkext_{tag}.s"], check=True)
lo, ln = norm(f"{d}/.mkext_o.o"), norm(f"{d}/.mkext_n.o")
for tag in "on":
    for ext in ("s", "o"): os.remove(f"{d}/.mkext_{tag}.{ext}")
hunks = [h for h in difflib.SequenceMatcher(a=lo, b=ln, autojunk=False).get_opcodes() if h[0] != "equal"]
pro_end = lo.index("<label_LoadArgsEnd>:")
epi = next(i for i, x in enumerate(lo) if x.startswith("s_load_b512 s[48:63], s[0:1], 0x5c"))
outside = [h for h in hunks if not (h[2] <= pro_end or (epi <= h[1] and h[2] <= epi + 2))]
print(f"instructions: {len(lo)} -> {len(ln)}; differing hunks {len(hunks)}, outside the prologue (old lines 0..{pro_end}) and the "
      f"epilogue loads (old lines {epi}..{epi + 1}): {len(outside)}")
for h in hunks:
    print(f"  {h[0]} old {h[1]}..{h[2]} ({h[2] - h[1]} lines) -> new {h[3]}..{h[4]} ({h[4] - h[3]} lines); old first: {lo[h[1]] if h[2] > h[1] else '-'}")
hunks = outside
bad = [k for k, v in orig_l.items() if v >= orig_l["label_LoadArgsEnd"] and (l[k] - v) % 256 != 0]
print(f"labels after the prologue whose address modulo 256 changed: {len(bad)} {bad[:5]}")
if hunks or bad: sys.exit(1)
