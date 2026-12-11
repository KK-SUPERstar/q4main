#!/bin/bash
# 离线编译证据：只用 DTK 自带 clang-18 做 -fsyntax-only，不需要 GPU。
# 目的是证明 decode_graph.hpp 在真机头文件下语义与 API 均成立（不是仿真）。
set -uo pipefail
cd /public/home/ac9nhstknb/q4main
DTK=/public/software/compiler/dtk-26.04
CXX=$DTK/aillvm/bin/clang-18
INC="-I$DTK/hip/include -I$DTK/include -Iops/gfx936/include"
for std in c++17 c++20; do
  echo "== $std =="
  $CXX -std=$std --offload-arch=gfx936 -fsyntax-only -x hip -nogpuinc -I/public/software/compiler/dtk-26.04/aillvm/lib/clang/18 -D__HIP_PLATFORM_AMD__ $INC ops/gfx936/include/q4/decode_graph.hpp \
    && echo "SYNTAX_OK $std" || echo "SYNTAX_FAIL $std"
done
echo "== api probe (hipGraphInstantiate 签名与 capture mode 枚举) =="
grep -rn "hipGraphInstantiate\b" $DTK/hip/include/hip/*.h 2>/dev/null | head -3
grep -rn "hipStreamCaptureModeThreadLocal" $DTK/hip/include/hip/*.h 2>/dev/null | head -2
echo "== hipGraphInstantiate 原型 =="
sed -n '7898,7906p' /public/software/compiler/dtk-26.04/hip/include/hip/hip_runtime_api.h
