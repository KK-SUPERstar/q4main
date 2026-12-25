# Qwen4 gfx936 Monokernel (L15 handoff)

This directory carries the actual gfx936 BF16 Monokernel optimization source, build script, tests and reports from the local q4mono working history. It is additive: no existing q4main production files are overwritten.

## Layout

- `src/` — L15 fused-segment kernel sources: `mono_runtime.cuh`, `hc_seg.inc`, `gdn_seg1_m_chain.inc`, `moe_seg2_chain.inc`, `mono_layer_split.hip`.
- `build/build_l15.sh` — reproducible hipcc build matching frozen L15 (`libq4layersplit_optl15.so`).
- `tests/` — token gate, full-dump verifier and cross-request isolation checks.
- `reports/` — L15 exactness/performance report and full-chain profiling report.
- `evidence/` — frozen source manifests and SHA256 records.

## Frozen traceability

| Frozen version | q4mono tag / commit | library SHA256 |
|---|---|---|
| exact_l5 | `exp-mono-exact-l5` / `276f04df90fd455e77a40191a0b2e2ee53a85fae` | `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32` |
| L15 | `exp-mono-l15` / `4824363656cd3b1253b0e85791dc629edabcbae4` | `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216` |
| 117 tok/s fast experiment (not deliverable) | `exp-mono-prod-117tok` / `07ec1f1deca890095ae09bea6cdcdd1b05a0d462` | reference_exact FAIL |

L15 source file SHA256 values are recorded in `evidence/SHA256SUMS.l15`. exact_l5 frozen source hashes are in `evidence/SHA256SUMS.exact_l5`; the exact_l5 `.so` can be rebuilt by checking out q4mono commit `276f04d` (or applying the reverse L15 delta) and running the same hipcc command.

## Reproducible build

Prerequisites on a gfx936 host: DTK `/opt/dtk/bin/hipcc`, `du_mma.h` on the compiler include path.

```bash
bash monokernel/build/build_l15.sh
sha256sum build/libq4layersplit_optl15.so
# expected: 5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216
```

The build is CPU-side compilation; it does not need a GPU. Runtime validation requires the gfx936 TP2 service and real BF16 weights, and must preserve the mandatory reference_exact / repeat_exact / cross-request isolation / production token gates. L15 production result: 111.577 tok/s, TPOT 8.962 ms, E[tokens]=2.125; base1220 reference: 100.909 tok/s.
