#!/bin/bash
# ABI 冻结的第二半：只固定 SIF 不够，sandbox 是可变目录，必须固定其内容指纹。
# 输出 docs/ABI_SANDBOX_FINGERPRINT.txt，与 ABI_FREEZE.md 一起作为运行前置。
set -uo pipefail
SB=${1:-/public/home/scnlt6gwid/q4sandbox}
OUT=${2:-docs/ABI_SANDBOX_FINGERPRINT.txt}
cd /public/home/scnlt6gwid/q4main
{
  echo "# sandbox fingerprint $(date -Iseconds)"
  echo "sandbox=$SB"
  echo "image_sha256=$(sha256sum /public/software/VersionHub/af3/ai4s-af3_dtk25042.sif | cut -d' ' -f1)"
  echo "sandbox_bytes=$(du -sb "$SB" | cut -f1)"
  echo "entry_count=$(find "$SB" -xdev | wc -l)"
  echo "-- key files --"
  for f in usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
           usr/lib/x86_64-linux-gnu/libc.so.6 \
           usr/lib/x86_64-linux-gnu/libgcc_s.so.1 \
           opt/dtk/lib/libamdhip64.so \
           usr/bin/python3.10; do
    if [ -e "$SB/$f" ]; then
      printf '%s %s %s\n' "$(sha256sum "$SB/$f" 2>/dev/null | cut -d' ' -f1)" \
        "$(readlink -f "$SB/$f" | sed "s|$SB||")" "$f"
    else
      printf 'MISSING - %s\n' "$f"
    fi
  done
  echo "-- pinned libstdc++ --"
  echo "libs/gcc13 $(sha256sum libs/gcc13/libstdc++.so.6.0.32 | cut -d' ' -f1)"
  echo "-- compiler --"
  echo "clang18 $(sha256sum /public/software/compiler/dtk-26.04/aillvm/bin/clang-18 | cut -d' ' -f1)"
  /public/software/compiler/dtk-26.04/aillvm/bin/clang-18 --version | head -1
} > "$OUT" 2>&1
echo "written $OUT"
