# 2026-12-20 宿主侧 + 内核优化（runK 之后 → 111 tok/s）

采集自 [REDACTED_USER] 容器 `[REDACTED_INSTANCE][REDACTED_USER]-48713`，
`/root/private_data/q4-release-dist/q4-release`（末次运行 12-20 12:33）。
本目录只放**可在无卡环境保管**的产物：模块源码、压测 json、运行配置与日志。
不包含：模型权重（105.8 GiB）、发布包二进制（1.71 GiB，见 packaging/ 与外部链接）、
`runs/*/imports` 的完整 site-packages 镜像（仅保留 manifest 里的文件清单与哈希）。

## 模块（tools/cluster_shim/）
| 文件 | 作用 | 关键收益 |
|---|---|---|
| `q4_runtime_numa.py` | 按 rank 自动绑核 + membind（默认开，已绑则 compat-verify） | attn_build 17.2→9.55 ms，偏斜 3.77→2.08 ms，+3.5% |
| `q4_host_fast.py` | prepare_inputs / VocabParallelEmbedding 快路径 | 99.0 tok/s |
| `q4_head_fast.py` | lm_head 直调 Triton（BM16/BN32/BK256/warps4）+ draft GEMV split-K | 563→419 µs；配合后续 →111.3 |
| `q4_gdn_fast.py` | GDN core_attn_out 用 empty 替代 zeros | 消 30 个 per-layer fill kernel，109.9 |
| `q4_moe_tune.py` | MoE tile 配置注入（实测默认已最优，无收益，保留为证据） | 无 |
| `q4_attn_fast.py` | GDN builder 快路径（runL 首版分叉，已修 epoch 失效） | 修复后验收 |
| `sitecustomize.py` | meta_path 注入器（site-packages 有 sha256 pin，改源码会被拒） | 6 个模块可开关、可回退 |
| `backups/` | 各阶段 .bak 与 runL 原始版本 | 回退用 |

## 结果（results/）
- `final1.json`：111.472 tok/s / TPOT 8.971 ms（四轮 120.507/111.472/105.408/127.296）
- `final2.json`：110.860 / 9.020（采样基线 K=2）
- `greedy_div8_warm.json` / 采样类：T=0.7 top_p=0.8 top_k=20，8/8 破 100，median 110.668
- `hostfast1.json` 99.044 → `nocopy1` 107.751 → `gemp1` 109.934 → `hcfg1` 111.315
- 失败/无收益实验：`moeA`、`nat2`、`k1a`（75.5）、`k3a`（103.2）、`hcc1`（分叉）、`sd1`（分叉）

## 口径
单并发、decode 阶段、n=256、ignore_eos、固定 seed、四轮中位；每项须
`reference_exact=true` 且 `repeat_exact=true` 才计入基线。插桩轮只用于归因。

## 与主线的衔接
基线为 12-17 主线（`R36` 40128ed）。本目录内容尚未并入 `src/`，属于运行时注入层，
后续需要时按 R 编号下沉为正式代码。
