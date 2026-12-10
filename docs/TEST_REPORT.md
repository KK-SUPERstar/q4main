# TEST_REPORT

Round: 2026-12-10 (CPU-side, gfx936 target, no GPU)

| # | Test | Command | Result | Evidence |
|---|---|---|---|---|
| 1 | DTK 26.04 loadable | `. dtk-26.04/env.sh; hipcc --version` | PASS | dcc 25.10.0-0, clang 17.0.0 |
| 2 | gfx936 op build | `build_ops.sh gfx936` | PASS | 3 libs, arch=[gfx936], sizes 48376/28624/56280 |
| 3 | multi-arch op build | `build_ops.sh multi` | PASS | arch=[gfx906 gfx928 gfx936], 101624/49104/117720 |
| 4 | gfx906 op build | `build_ops.sh gfx906` | PASS | arch=[gfx906], 43512/27840/54392 |
| 5 | ABI symbol export | `nm -D --defined-only` | PASS | gdn: q4_gdn_conv1d/q4_gdn_decode; gemv: q4_gemv_f16/q4_gemv_pick/q4_probe; moe: q4_moe_fused/q4_moe_pick |
| 6 | no missing dyn dep | `ldd` | PASS | zero "not found" |
| 7 | torch import | `$Q4PY -c "import torch"` | PASS | 2.10.0, hip 6.3.26113, devcount 0 |
| 8 | vllm import | `import vllm` | PASS | 0.32.0 |
| 9 | vllm_fl import | `import vllm_fl` | PASS | ok |
| 10 | one-shot env | `source activate_q4env.sh` | PASS | torch+vllm both import |

## NOT tested (blocked on GPU)
- gfx936 op actual execution and numerical correctness
- two-card collective communication (RCCL)
- worker independent init
- single-layer / full-model forward
- vLLM TP2 service start
- OpenAI /v1/chat/completions
- MoE native op vs reference
- performance numbers

## Caveats
- `get hyhal driver version error!` / `Could not open /var/log/hylog/.` appear on
  every import on the CPU node. Expected without driver; does not affect import.
- devcount=0 is correct for a node without DCU.
