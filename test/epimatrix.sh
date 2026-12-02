#!/bin/bash
# epimatrix.sh: build/epicheck over the output-epilogue kernels (tools/mkepi.py): edge shapes (partial M and N tiles, M below a tile,
# every loop exit of K), null token scales / bias, NaN and inf inputs, and the four shapes of the request when FULL=1.
# The fused int8 kernels (--addc, --glu) over the same shapes.  Prints RUNS / FAILED.  Written by Claude (AI), 2026-12-02.
cd "$(dirname "$0")/.."
SHAPES="1024:1000:1024 1000:1000:1024 64:1:64 4:33:64 128:128:128 256:129:192 384:255:256 512:300:320 640:257:384 1088:2049:448 5120:904:5376 2048:1:14336 3072:17:5120 100:300:640"
[ -n "$FULL" ] && SHAPES="$SHAPES 28672:10792:5376 21504:10792:5376 13824:12000:5120 5120:12000:5120"
fail=0; n=0
for s in $SHAPES; do IFS=: read M N K <<< "$s"
  for v in fp8_gemm_bf16:frank_v2_bf16 fp8_gemm_f16:frank_v2_f16 i8_gemm_bf16:frank_v2_i8_bf16 i8_gemm_f16:frank_v2_i8_f16 i8_gemm_f32:frank_v2_i8_f32; do
    for env in "X=0" "NULLTOK=1" "NULLBIAS=1" "NULLTOK=1 NULLBIAS=1" "NANTEST=1"; do
      [ "$env" != "X=0" ] && [ "$s" != "1000:1000:1024" ] && [ "$s" != "4:33:64" ] && continue
      out=$(env $env SAMPLE=3000 build/epicheck build/${v#*:}.co frank_${v%%:*} $M $N $K 2>&1); rc=$?; n=$((n + 1))
      [ $rc -ne 0 ] && { fail=$((fail + 1)); echo "FAIL [$env] $out"; }
    done
  done
done
# the fused int8 kernels (mkepi.py --addc / --glu): C read and written in place too, null token scales, NaN / inf
for s in $SHAPES; do IFS=: read M N K <<< "$s"
  for v in i8_gemm_f32_addc:frank_v2_i8_addc i8_gemm_glu:frank_v2_i8_glu; do
    for env in "X=0" "INPLACE=1" "NULLTOK=1" "NANTEST=1"; do
      [ "$env" = "INPLACE=1" ] && [ "${v%%:*}" = "i8_gemm_glu" ] && continue
      [ "$env" != "X=0" ] && [ "$env" != "INPLACE=1" ] && [ "$s" != "1000:1000:1024" ] && [ "$s" != "4:33:64" ] && continue
      out=$(env $env SAMPLE=3000 build/epicheck build/${v#*:}.co frank_${v%%:*} $M $N $K 2>&1); rc=$?; n=$((n + 1))
      [ $rc -ne 0 ] && { fail=$((fail + 1)); echo "FAIL [$env] $out"; }
    done
  done
done
echo "RUNS $n FAILED $fail"
