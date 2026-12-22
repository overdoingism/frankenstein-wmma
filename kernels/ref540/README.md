# ref540

`tensile540.s`: hipBLASLt's MT96x128x64 bf16 TN kernel (16x16x16 WMMA, f32 accumulation), regenerated with TensileLite (ROCm 10.0.0's
hipBLASLt sources, MIT) from logic solution 540 of `gfx1201_Cijk_Alik_Bljk_BBS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs.yaml`:

```bash
python3 tools/mklogic.py 540 logic540 $HIPBLASLT_SRC/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1201/GridBased/gfx1201_Cijk_Alik_Bljk_BBS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs.yaml
tools/tcl.sh $PWD/logic540 $PWD/tcl540      # the .s in tcl540/build_tmp/*/assembly/
```

hipBLASLt 100401 runs it as solution index 107350 (`TENSILE_DB=0x40` prints the kernel's name and the arguments; kernel info 0x01200001 /
0x08010008 are the values it passes, used by `tools/build.sh`).  Input of `tools/mkext.py` and `tools/mkbf16glu.py`.  Written by Claude (AI).
