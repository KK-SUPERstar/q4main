# Qwen4 v0.1 发布说明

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
