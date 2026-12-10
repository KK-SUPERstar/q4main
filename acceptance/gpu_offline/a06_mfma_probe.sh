#!/bin/bash
# A06 MFMA/ISA evidence probe (CPU-only, no accelerator).
# Captures raw tool output for acceptance/reports/mfma_finding.md.
set +eu

source /public/home/ac9nhstknb/q4main/tools/activate_q4env.sh 2>/dev/null
DTK=${Q4DTK:-/public/software/compiler/dtk-26.04}
MC=$DTK/aillvm/bin/llvm-mc
MCA=$DTK/aillvm/bin/llvm-mca
LLC=$DTK/llvm/bin/llc
OUT=/public/home/ac9nhstknb/q4main/acceptance/evidence/hsaco_gfx936/mc_mca_probe.txt
: > "$OUT"

say() { echo "$*" >> "$OUT"; }

say "=== tool versions ==="
for t in "$MC" "$MCA" "$LLC"; do
  say "-- $t"; "$t" --version 2>&1 | head -2 >> "$OUT"
done

probe() {
  local cpu=$1 ins=$2 label=$3
  local asm=/tmp/a06_mfma_$$.s
  printf ".text\n%s\n" "$ins" > "$asm"
  say ""
  say "### $label | mcpu=$cpu | ins=$ins"
  "$MC" -triple=amdgcn-amd-amdhsa -mcpu="$cpu" -o /dev/null "$asm" 2>&1 | head -4 >> "$OUT"
  say "[mc rc=${PIPESTATUS[0]}]"
  rm -f "$asm"
}

for cpu in gfx936 gfx90a gfx942 gfx906; do
  probe "$cpu" "s_endpgm" "trivial-endpgm"
  probe "$cpu" "v_mfma_f32_16x16x16_f16 v[0:3], v[4:7], v[8:11], v[0:3]" "MFMA-f32-16x16x16-f16"
  probe "$cpu" "v_mfma_f32_32x32x8_f16 v[0:15], v[16:19], v[20:23], v[0:15]" "MFMA-f32-32x32x8-f16"
  probe "$cpu" "v_mmac_f32_16x16x16_f16 v[0:3], v[4:7], v[8:11], v[0:3]" "MMAC-f32-16x16x16-f16"
  probe "$cpu" "v_mmac_i32_16x16x32_i8 v[0:3], v[4:7], v[8:11], v[0:3]" "MMAC-i32-16x16x32-i8"
  probe "$cpu" "v_dot2_f32_f16 v0, v1, v2, v3" "DOT2-f32-f16"
  probe "$cpu" "v_dot4_i32_i8 v0, v1, v2, v3" "DOT4-i32-i8"
  probe "$cpu" "matrix_load_b16 v[0:3], v[4:5], v6, off" "MATRIX-LOAD-b16"
done

say ""
say "=== llc -mattr=help: matrix / feature bundles present in this backend ==="
"$LLC" -march=amdgcn -mattr=help 2>&1 | grep -Ei "mai-insts|mmop|bowen-mls|hcu-mls|gfx936-insts|gfx90a-insts|gfx940-insts" >> "$OUT"

say ""
say "=== BuiltinsAMDGPU.def: feature gating of mfma / mmac builtins ==="
grep -nE "builtin_amdgcn_mfma|builtin_amdgcn_mmac" "$DTK/dcc/include/clang/Basic/BuiltinsAMDGPU.def" >> "$OUT" 2>&1

say ""
say "=== llvm-mca scheduling model check ==="
asm=/tmp/a06_mca_$$.s
printf ".text\ns_endpgm\n" > "$asm"
for cpu in gfx936 gfx90a gfx942; do
  say "--- mca mcpu=$cpu --mtriple=amdgcn-amd-amdhsa"
  "$MCA" --mtriple=amdgcn-amd-amdhsa -mcpu="$cpu" -timeline "$asm" 2>&1 | head -12 >> "$OUT"
  say "[mca rc=${PIPESTATUS[0]}]"
done
rm -f "$asm"
echo "probe written: $OUT"
