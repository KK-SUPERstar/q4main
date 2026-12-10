#!/bin/bash
# Run cluster-provided official benchmarks for gfx906 (no custom code where a tool exists).
D=/public/software/compiler/rocm/dtk-26.10
source "$D/env.sh"
W=/public/home/scnlt6gwid/gfx906_ops
mkdir -p "$W/samples" "$W/results" "$W/logs"
TS=$(date +%Y%m%d_%H%M%S)

for s in 1_Utilities/hipBusBandwidth 0_Simple/hipDispatchLatency 0_Simple/streams 0_Simple/occupancy; do
  n=$(basename "$s")
  [ -d "$W/samples/$n" ] || cp -r "$D/hip/samples/$s" "$W/samples/"
done

for n in hipBusBandwidth hipDispatchLatency streams occupancy; do
  echo "=== build $n ==="
  ( cd "$W/samples/$n" && make -j8 2>&1 | tail -4 )
done

echo "=== hipBusBandwidth (official) ==="
"$W/samples/hipBusBandwidth/hipBusBandwidth" 2>&1 | tee "$W/results/hipBusBandwidth_$TS.txt" | tail -45

echo "=== hipDispatchLatency (official) ==="
"$W/samples/hipDispatchLatency/hipDispatchLatency" 2>&1 | tee "$W/results/hipDispatchLatency_$TS.txt" | tail -25

echo "=== rocm-bandwidth-test help ==="
"$D/bin/rocm-bandwidth-test" --help 2>&1 | head -25

echo "=== hipInfo ==="
( cd "$W/samples" && [ -d hipInfo ] || cp -r "$D/hip/samples/1_Utilities/hipInfo" . )
( cd "$W/samples/hipInfo" && make -j8 >/dev/null 2>&1; ./hipInfo 2>&1 | head -40 )
echo ALL_DONE
