#!/bin/bash
# run-standalone-checks.sh: the checks of the host API (host/frank_wmma.h) and of the row / token tails, on a gfx1201 GPU.
# Builds (tools/build.sh), then runs, in order (one line per run; RUNS / FAILED / SKIPPED at the end; exit 0 when nothing failed):
#   1. build/refcheck (CPU only): the reference against brute force; the quantization kernel's chunk code         -> PASS
#   2. the code objects' sha256 against those of 2026-12-11 (information: another assembler may differ)
#   3. build/extcheck FRAG=1 REFCO=build/frank626.co: frank_v2 (the fragment layout, padded operands) against the reference
#      kernel on row-major operands, at row / token tails (weight rows M 1 .. 8192, tokens N 1 .. 2048), beta 0 / 1 / in place
#                                                                                                                  -> bit-identical
#   4. build/extcheck FRAG=1 against hipBLASLt's solution 626 (by name) where hipBLASLt runs it in one pass (its split of K is 1
#      for the shape), else SKIP; the existing large shapes with IDX=131358                                       -> bit-identical
#   5. build/gsucheck GSUCO=build/frank_v2_gsu.co: the split-K kernel at the shapes hipBLASLt splits, against hipBLASLt's
#      split (solution 131364; SKIP when hipBLASLt does not offer it)                                             -> bit-identical
#   6. build/hostcheck: the host API end to end (quantization bit for bit against the CPU reference, the GEMM bit for bit
#      against frank626 in one pass and per slice, the production call against the exact dot products)          -> PASS
# The GPU should be otherwise idle only to keep the run short: no speed is measured, the results do not depend on other load.
# Logs in build/standalone-checks/.  Written by Claude (AI), 2026-12-11.  MIT (LICENSE).
set -u
cd "$(dirname "$0")/.."
mkdir -p build/standalone-checks
L=build/standalone-checks
tools/build.sh > $L/build.log 2>&1 || { echo "build failed: $L/build.log"; exit 1; }

runs=0; fail=0; skip=0
ok()   { runs=$((runs + 1)); printf '%-74s PASS\n' "$1"; }
bad()  { runs=$((runs + 1)); fail=$((fail + 1)); printf '%-74s FAIL (%s)\n' "$1" "$2"; }
skp()  { skip=$((skip + 1)); printf '%-74s SKIP (%s)\n' "$1" "$2"; }

# 1. the CPU reference
if build/refcheck > $L/refcheck.log 2>&1; then ok "refcheck (CPU)"; else bad "refcheck (CPU)" "$L/refcheck.log"; fi

# 2. the code objects
declare -A SHA=( [frank626.co]=d92f86d07026837f [frank_v2.co]=af5de0cb175c1067 [frank_v2_gsu.co]=eba3bdfddac058fb )
for f in "${!SHA[@]}"; do
  h=$(sha256sum build/$f | cut -c1-16)
  [ "$h" = "${SHA[$f]}" ] && echo "# $f: the same bytes as on 2026-12-11" || echo "# $f: sha256 $h differs from 2026-12-11's ${SHA[$f]} (information)"
done

# weight rows M, tokens N, K: the tails (a 35B-A3B model's projections split over 3 GPUs, its 260-row hyper-connection projections and
# K-256 ones, small M / N, M % 4 != 0)
TAILS="20:512:2048 24:683:2048 20:2048:2048 64:2048:2048 260:2048:8192 324:512:10240 256:683:8192 1:1:64 4:33:64 17:33:128 63:65:192
100:300:640 1000:1000:1024 130:300:192 1001:65:128 3840:683:2048 4608:683:2048 8192:683:256 2048:1000:512 2048:2048:4096 48:2048:5248"
# hipBLASLt's split of K for its solution 626 at a shape: min(max(1, K / 64 / 3), max(1, CUs / workgroups)), CUs 32
gsu() { local w=$(( (($1 + 127) / 128) * (($2 + 127) / 128) )) a=$(( $3 / 64 / 3 )) b; [ $a -lt 1 ] && a=1; b=$(( 32 / w )); [ $b -lt 1 ] && b=1
        echo $(( a < b ? a : b )); }

# 3. v2 against the reference kernel at the tails
for s in $TAILS; do IFS=: read M N K <<< "$s"
  n="extcheck v2 = frank626, M $M N $N K $K"
  if FRAG=1 REFCO=build/frank626.co build/extcheck build/frank_v2.co $M $N $K > $L/ext-ref-$M-$N-$K.log 2>&1; then ok "$n"
  else bad "$n" "$L/ext-ref-$M-$N-$K.log"; fi
done

# 4. v2 against hipBLASLt where it runs solution 626 in one pass; the existing large shapes by index
for s in $TAILS; do IFS=: read M N K <<< "$s"
  n="extcheck v2 = hipBLASLt 626, M $M N $N K $K"
  [ "$(gsu $M $N $K)" -gt 1 ] && { skp "$n" "hipBLASLt splits K here: step 5"; continue; }
  FRAG=1 build/extcheck build/frank_v2.co $M $N $K > $L/ext-blt-$M-$N-$K.log 2>&1; rc=$?
  if grep -q "requested solution NOT offered" $L/ext-blt-$M-$N-$K.log; then skp "$n" "626 not offered"
  elif [ $rc -eq 0 ]; then ok "$n"; else bad "$n" "$L/ext-blt-$M-$N-$K.log"; fi
done
for s in 17408:2048:5248 5120:2048:17536 5120:904:6272 10240:2048:5248; do IFS=: read M N K <<< "$s"
  n="extcheck v2 = hipBLASLt 131358, M $M N $N K $K (existing shape)"
  if FRAG=1 IDX=131358 build/extcheck build/frank_v2.co $M $N $K > $L/ext-idx-$M-$N-$K.log 2>&1; then ok "$n"
  elif grep -q "requested solution NOT offered" $L/ext-idx-$M-$N-$K.log; then skp "$n" "131358 not offered"
  else bad "$n" "$L/ext-idx-$M-$N-$K.log"; fi
done

# 5. the split-K kernel against hipBLASLt's split where hipBLASLt splits
for s in $TAILS; do IFS=: read M N K <<< "$s"
  g=$(gsu $M $N $K); [ "$g" -le 1 ] && continue
  n="gsucheck split-K kernel = hipBLASLt, M $M N $N K $K ($g slices)"
  GSUCO=build/frank_v2_gsu.co build/gsucheck build/frank_v2.co $M $N $K > $L/gsu-$M-$N-$K.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then ok "$n"; elif [ $rc -eq 3 ]; then skp "$n" "131364 not offered"; else bad "$n" "$L/gsu-$M-$N-$K.log"; fi
done

# 6. the host API
if build/hostcheck build > $L/hostcheck.log 2>&1; then ok "hostcheck ($(grep -o 'RUNS [0-9]* FAILED [0-9]*' $L/hostcheck.log))"
else bad "hostcheck" "$L/hostcheck.log: $(grep -c '^FAIL case' $L/hostcheck.log) failed checks"; fi

echo "RUNS $runs FAILED $fail SKIPPED $skip"
[ $fail -eq 0 ]
