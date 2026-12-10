# Decode MoE candidate registry (M<64 slice)

This note declares how the decode-path candidates index into the same
candidate-registry convention used by the main agent's DUMMA matrix tiles at
commit `f683cd2`. It does **not** modify the main agent's bench file
(`ops/gfx906/bench/bench_dumma_candidates.cpp`) or `gemm_dumma_candidates.hip`.

## Index convention alignment

| Layer | Main agent (M>=64) | This slice (M<64) |
|---|---|---|
| Candidate symbol | `q4_gemm_dumma_cNN` | `q4_moe_gemv_d00`, `q4_moe_grouped_d00…d03` |
| Registry table | `CANDS[]` in `bench_dumma_candidates.cpp` (name + fn pointer) | declared here; same two-column shape (name + `extern "C"` fn) |
| Tile descriptor table | parallel `TILES[]` `{BM,BN,BK,db}` indexed 1:1 with `CANDS[]` | parallel descriptor table below, indexed 1:1 with the decode symbols |
| Dispatch contract | `int fn(const void* A, const void* B, void* C, int M, int N, int K, void* stream);` returns `-1` on fallback | decode stubs keep the same `extern "C"` return-int / fallback-negative shape; extra routing/weight args follow the tensors |

The real-device autotune / selection driver that loads the `c00…c15` DUMMA
entries can reuse the same registry loader: each decode entry exposes a stable
string name and an `extern "C"` entry point, and the descriptor table below is
the decode equivalent of `TILES[]`.

## Decode candidate descriptors

| Candidate id | Source | Path / shape descriptor | Dispatch stub | Notes |
|---|---|---|---|---|
| `q4_moe_gemv_d00` | `ops/gfx906/src/moe/moe_gemv_decode.hip` | GEMV, M=1; K_UP=2048, I=512, N_DOWN=2048; top-8 + shared, single launch | `q4_moe_gemv_d00(Wgu,Wd,x,ids,w,Wgu_s,Wd_s,ws,Y,stream)` | vectorized bf16 FMA; no matrix core; fp32 accumulate |
| `q4_moe_grouped_d00` | `ops/gfx906/src/moe/moe_grouped_gemm_decode.hip` | grouped GEMM, padded M=8; same K/I/N | `q4_moe_grouped_d00(...,X,ids,w,...,Y,M,stream)` | vectorized bf16 FMA; no matrix core |
| `q4_moe_grouped_d01` | same | grouped GEMM, padded M=16 | `q4_moe_grouped_d01(...)` | vectorized bf16 FMA; no matrix core |
| `q4_moe_grouped_d02` | same | grouped GEMM, padded M=32 | `q4_moe_grouped_d02(...)` | vectorized bf16 FMA; no matrix core |
| `q4_moe_grouped_d03` | same | grouped GEMM, padded M=64 | `q4_moe_grouped_d03(...)` | vectorized bf16 FMA; no matrix core |

## MMA policy (decode slice)

- M<16: matrix core is **not** issued by design (bandwidth/launch-bound, see
  report). The FMA path is the only shipped variant.
- M near 64: a `du_mma` 16x16x16 bf16 mmac variant was evaluated but **not
  instantiated** in this round (cut under the time box). It would live behind a
  `Q4_ENABLE_GROUP_MMA` guard in `moe_grouped_gemm_decode.hip`; its ISA and
  bandwidth are real-device待验证 items.
- No decode candidate lowers to `v_mmac` in the shipped build (verified offline,
  see `isa_report.json`).
