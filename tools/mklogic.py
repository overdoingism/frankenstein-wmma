#!/usr/bin/env python3
# mklogic.py SOLUTION_INDEX OUTDIR [LOGIC.yaml]: one solution of hipBLASLt's gfx1201 logic file (default: the fp8 TN file with
# alpha vector and B scale, $HIPBLASLT_SRC/library/.../gfx1201/GridBased/...F8SS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs.yaml) as a
# logic file of its own, for tcl.sh (TensileCreateLibrary --keep-build-tmp) to regenerate that kernel's .s.  Logic solution 626 is
# the MT128x128x64 kernel hipBLASLt 100401 runs for large fp8 TN shapes (run-time index 131358); regenerated, its machine code
# equals the shipped kernel's bit for bit.  Written by Claude (AI), 2026-11-28.
import copy, os, sys, yaml
L = (os.environ.get("HIPBLASLT_SRC", os.path.expanduser("~/lf-work/rocm-libraries-10.0/projects/hipblaslt")) +
     "/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1201/GridBased/"
     "gfx1201_Cijk_Alik_Bljk_F8SS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs.yaml")
idx, out = int(sys.argv[1]), sys.argv[2]
src = sys.argv[3] if len(sys.argv) > 3 else L
d = yaml.load(open(src), Loader=yaml.CSafeLoader)
s = copy.deepcopy([x for x in d[5] if x["SolutionIndex"] == idx][0])
s["SolutionIndex"] = 0
d[5] = [s]
d[7] = [[[17408, 2048, 1, 5248], [0, 100.0]]]   # one size row pointing at it (TensileCreateLibrary needs the table, not the size)
os.makedirs(f"{out}/gfx1201/GridBased", exist_ok=True)
yaml.dump(d, open(f"{out}/gfx1201/GridBased/{os.path.basename(src)}", "w"), Dumper=yaml.CSafeDumper, default_flow_style=None)
print(s["SolutionNameMin"])
