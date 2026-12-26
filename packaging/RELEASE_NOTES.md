# Qwen4 发布说明（Release Notes）

> 当前有效发布说明（更新于 2026-12-26）。页面底部 `<details>` 中保留了早期 `20.5 tok/s` 的 v0.1 原始发布说明作为历史快照，**它不是当前版本的交付指标**。

## 当前正式生产基线（非 GitHub Release 标签，生产运行快照）

- 模型与精度：Qwen4-35B-A3B，BF16 权重（105.84 GiB，33 个 safetensors）+ FP32 GDN 状态（不依赖 INT8/FP8 量化）。
- 硬件与框架：2× 海光 HCU gfx936（各 65,520 MiB），TP2，DTK 26.04（HIP 6.3.26113），Python 3.10.22，PyTorch 2.10.0，vLLM `0.32.0+flagos`。
- **性能基线：127.683 TPS（TPOT 7.832 ms/token，decode-only 不含 TTFT，单并发，MTP K=2，`n=256` Greedy）**。200 TPS 目标尚未达成。
- OpenAI 兼容接口：`/v1/completions`、`/v1/chat/completions`、`/v1/models`、`/health`。
- 默认安全约束：`--max-num-seqs 1`（严格逐位 token 一致性要求）；Mono Runtime 与未转正实验开关全部默认关闭。
- 部署快速入门与路径注意事项：见 [docs/QUICKSTART.md](../docs/QUICKSTART.md)。

## Mono Runtime v1 预发布（`v0.1.0-rc.1`，GitHub Pre-release）

- **Tag**：`v0.1.0-rc.1` — annotated tag `a1ef5270cd11884ac8279d02e15281ed4ee397eb` → 原始提交 `99dd54bc9f0079c7a70581287d1fa6613a9fa098`。
- **Release 页面**：https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1 （明确标记 **Pre-release**，非 Draft，非生产稳定版）。
- **附件**：`q4_mono_runtime_v1_20261226.tar.gz`（351,596 字节，SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`）。这是 Mono Runtime 运行时覆盖包（含 34 个源文件、构建脚本与验收工具），**不含模型权重和完整 vLLM 环境**。
- **独立 40 层 Runtime 验收**：30 GDN + 10 QSA、BF16、TP2 连续执行、多 Graph 切换、100 步 lockstep 压力通过；Host AR 与 RCCL 输出逐位一致（`neq=0`）。
  - **40 层 Graph：RCCL 12.46 ms/step → Host AR 11.68 ms/step，净回收约 0.78 ms/step（实测 0.7775 ms）**。
  - 注意：0.78 ms 是**节省的时间差**，不是 40 层执行总耗时，也不能直接当成完整生产 Step 的端到端收益。
- **Tag 后分支候选补充（未包含在该 tag 包内）**：
  - Host AR 超时守护（`hostar_guard.py` / `HOSTAR_GUARD.md`，在集成分支上）：全 Rank 共享错误状态并 fail-closed，禁止单 Rank 超时后擅自切回 RCCL。默认关闭（`Q4_MONO_COMM_GUARD=0`）。
  - Dense GEMV `mode=4` 无损候选：全模型 A/B/A **132.179 / 132.148 TPS**（同窗基线 127.381 / 127.377），精度与隔离门禁全过，作为候选留档，**未并入默认生产**（源码与复现见集成分支 `runtime/gemv_opt/` 与 `evidence/20261226_gemv_moe_p0/`）。

## 默认开关与回滚

- 默认关闭的关键开关：`Q4_MONO_RUNTIME=0`、`Q4_MONO_LAYER_ENTRY=0`、`Q4_FUSE_QSA_HC_PREP=0`、`Q4_DISPATCH_M3=0`、`Q4_HEAD_ARGMAX_FUSED=0`、`Q4_MTP_DRAFT_WHOLE=0`、`Q4_MONO_COMM_GUARD=0`。
- 回滚原则：移除或置 0 上述候选 env 后，两个 TP Rank **整组停启**；若替换过 `.so` 或覆盖 `.py` 文件，按 `release/install_manifest_head.json` 及发布前 SHA256 清单恢复。
- 完整开关矩阵、冲突与已证伪清单见 [docs/FEATURE_MATRIX.md](../docs/FEATURE_MATRIX.md)。

## 当前已知限制摘要

- 严格逐位一致性依赖单并发准入；多请求并发 near-tie 翻转回归未获解除认证。
- 长上下文（超出当前 `max_model_len=8192` 验证负载）未做正式基线承诺；单路 decode TPS 不代表并发总吞吐。
- 完整清单见 [docs/KNOWN_LIMITATIONS.md](../docs/KNOWN_LIMITATIONS.md)。

---

<details>
<summary><strong>历史附录：早期 v0.1 发布说明（约 20.5 TPS，48-token 旧基准，仅作历史快照，点击展开）</strong></summary>

以下原文完整保留自早期 v0.1 发布说明，其中的交付速度、发布范围和“未验证”状态均为当时历史时点记录，**不代表当前交付标准**。

## 交付能力

- Qwen4-35B-A3B，BF16，TP2（Hygon BW1000 ×2，gfx936），DTK 26.04；
- OpenAI 兼容接口（`/v1/chat/completions`、`/v1/models`、`/health`）；
- 单序列 decode 约 20.5 tok/s、TPOT 约 48.5 ms（48-token 基准，temperature 0、seed 123）；
- 自研算子已接线：MoE 间接索引、lm_head NT GEMV、GDN conv+scan、HC GEMV、GDN 融合；
- 起停与健康检查三件套（`packaging/scripts/`）。

## 并发一致性：已对齐，回归待验

`6e10500 fix: align GDN state and opt-in prefill GEMV arithmetic` 已做三处对齐：

- GDN 两条 recurrent 统一写持久 FP32 state（`inplace_final_state=True`）；
- `ssm_state_indices` 由 `[:num_actual_tokens]` 切片改为全量传入，消除 packed/generic 的索引口径差；
- prefill 侧 GEMV 也 opt-in 走 split-K（`Q4_GEMV_SPLITK_PREFILL=1`），保证 prefill/decode 逐行算术一致。

**尚未复测**：27 样本并发一致性、混合 prefill/decode 批的第 3 token 翻转。回归通过前，v0.1 仍按单序列交付。

## 根因留档（修改前的状态）

1. **并发输出与串行不一致。** 2/3/4 路请求与串行的 token 序列在 near-tie 处翻转（典型为第 3 个 token）。27 个样本中 16~17 个完全一致，其余分叉。
2. **根因已定位到 GDN 状态更新。** 纯 decode 走 packed recurrent（Q/K norm 除 `sqrt`、warp=1），混合 prefill/decode 走 generic recurrent（乘 `rsqrt`、warp=4）。同一输入、同一 FP32 初始 state 单步即产生差异，最大 7.45e-9，三个种子分别 91008 / 67363 / 44310 个 state 元素不同，递推 64 步后 BF16 输出翻转。
3. **首个数值偏差出现在 `linear_attn.core_pre_norm` 之前**（TP1 第 4 层、TP0 第 9 层，层号从 0 起），即 norm 上游的 `core_attn_out`，norm 本身 1620 次同输入对照逐位一致。
4. **`--max-num-seqs 1` 可规避**（27/27 一致，20.62 tok/s），但只是把并发退化为串行排队，不是修复。

## 使用建议

- 需要严格可复现输出时，用 `--max-num-seqs 1`；
- 需要并发吞吐时，接受"near-tie 处可能与串行不同"这一事实，不要用输出 sha 做跨批次一致性校验。

## 不作为交付内容

- split-K GEMV / top-K 内核：尚未取得生产收益证据，不进 v0.1；
- MTP：`release/prod_config/mtp_accept_v3.json` 里的 2.77× 为 PREDICTED（a=0.7 标称，未经真机校准），且 GDN state 回滚未验证，v0.1 不启用；
- 图捕获模式：`release/prod_config/qwen4_bw_bf16_tp2.json` 写 `enforce_eager: true`，与线上 `VLLM_FL_HYGON_GRAPH=1 + FULL_DECODE_ONLY` 不一致，发布前必须统一到一处。

## 复现基线

```
启动：packaging/scripts/start.sh
健康：packaging/scripts/health.sh          # 期望 /health=200
性能：tools/verify_decode_tp2.py           # 期望 ~20.5 tok/s
串行一致性：tools/verify_gdn_recurrent_consistency.py
```


</details>
