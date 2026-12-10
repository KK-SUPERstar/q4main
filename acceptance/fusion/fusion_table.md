| 排名 | ID | 候选 | 省 launch/step(推算) | 消除中间量 MiB(prefill,推算) | HBM 往返字节(推算) | BoltOPs | 风险 |
|---|---|---|---|---|---|---|---|
| 1 | C5 | 残差累加 + RMSNorm 融合 | 40 | 32.00 | 67108864 | 部分覆盖（自研 hc_combine_norm，attn 路径待推广） | 低-中：涉及多流 HC 状态的累加顺序，需保证 delayed combine 语义不被破坏。 |
| 2 | C1 | RMSNorm + RoPE 融合（Q/K 侧） | 20 | 18.00 | 37748736 | 部分覆盖（需移植到 QSA 主路径） | 低：只改 elementwise/旋转，不动 GEMM 形状与权重；RoPE 半维旋转边界需对拍。 |
| 3 | C4 | SiLU(gate) × up（SwiGLU）激活融合 | 80 | 9.00 | 18874368 | 未覆盖（需自研 epilogue/prologue 融合） | 中：epilogue 融合受 GEMM tile/累加器布局约束；若不改 GEMM，也可先做独立 silu_mul 合并版，数值需对拍 BF16。 |
| 4 | C6 | MoE 路由 top-k + 专家重排/对齐融合 | 40 | 0.00 | 0 | 未覆盖（需自研路由-重排融合） | 中：重排与分组块大小(BLOCK_SIZE_M)对齐耦合，改动需覆盖 padding 与无效专家分支。 |
| 5 | C7 | PLE 分组归一 + 空洞短卷积融合 | 1 | 0.00 | 0 | 未覆盖（自研 PLE 内核内融合） | 中：短卷积为 dilation=ngram 的分组卷积，归一化维与卷积分组需对齐；仅单层，影响面小。 |
| 6 | C2 | QKV 三合一投影 + 拆分 | 0 | 0.00 | 0 | 已由 BoltOPs / vLLM 封装覆盖，无需自研 | 无。 |
| 7 | C3 | MoE 专家 gate+up 投影融合 | 0 | 0.00 | 0 | 已由 BoltOPs / FusedMoE 覆盖，无需自研 | 无。 |
| 8 | C8 | KV cache 写入 + RoPE 融合（decode） | 0 | 0.00 | 0 | 部分覆盖（主路径已融合，回退路径待评估） | 低-中：cache 写入与 slot_mapping 绑定，需保证并发写无覆盖。 |
| 9 | C9 | AllReduce + 残差累加（TP2 通信侧，非算子融合） | 0 | 0.00 | 0 | 未覆盖（通信调度项，非算子侧） | 中-高：通信正确性与 TP 同步语义敏感，需真机验证不串 rank。 |
