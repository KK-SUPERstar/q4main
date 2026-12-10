# B14 算子融合机会分析报告（Qwen4-35B-A3B / Qwen4Exp）

> 口径标签：**已实现 / CPU 已验证 / 仿真已验证 / 待真机验证**。
> 本报告只做分析与候选梳理，**不写 kernel、不改算子源码**。所有收益数字均为**解析推算**，未在真机 profiler 上实测；未实测的收益一律记 `N/A（未实测）`，不给出百分比承诺。
> 复算脚本：`acceptance/fusion/fusion_analysis.py`（纯 CPU、无 torch 依赖）；机读结果：`acceptance/fusion/fusion_analysis.json`。

## 0. 范围与边界

- 仓库：`/public/home/ac9nhstknb/q4main`（main，HEAD `caee2ad`）。
- 生产链路源码：`/public/home/ac9nhstknb/qwen4_vllm/vendor_patches/vllm/models/qwen4_exp/amd/{model,qsa,indexer_qsa}.py`、`vendor_patches/vllm_fl/ops/fused_moe/fused_moe.py`；vLLM 源码在 `qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/`。
- 本报告**不碰** kernel 源码、`third_party/`、`ops/`、`acceptance/model/`、`acceptance/memory/`、`acceptance/roofline/`、`acceptance/perf_candidates/`、`acceptance/g0g9/`。
- 显存约束（背景，引自既有审计）：单卡可用 63.98 GiB、门槛 60.781 GiB、预算 48.208 GiB、余量 12.573 GiB；prefill T=2048 中间张量峰值 **0.388 GiB**（仿真已验证）。

### 0.1 参数快照（text_config，结构基准真相）

| 字段 | 值 | 字段 | 值 |
|---|---|---|---|
| hidden_size H | 2048 | num_hidden_layers L | 40 |
| experts E | 256 | top-k | 8 |
| expert intermediate N | 512 | shared intermediate Ns | 512 |
| query heads | 16 | KV heads | 2 |
| head_dim | 256 | vocab | 248320 |
| HC（多流） | 4 | HC lowrank | 256 |
| GDN key | 16×128 | GDN value | 32×128 |
| 全注意力层 | 10（QSA/indexer） | 线性注意力层 | 30（GDN） |
| PLE 层 | 1（`ple_layer_ids=[2]`，1-indexed） | MTP drafter | 1 层（可选） |
| dtype | BF16（2 B/elem） | TP | 2 |

> 结构断言与分片判定见 `acceptance/reports/model_structure_audit.md`（七项 PASS，CPU 已验证算术）。

---

## 1. 现有 dispatch 的 kernel 序列清点

> 说明：以下按“生产源码里实际调用的阶段”清点。**独立 kernel** 指该阶段触发一次设备 kernel launch；**已融合**指多个阶段合入同一定制 op / 同一 kernel。launch 计数为**静态分析推算**，未用 profiler 实测；实际数量随后端（Triton / aiter / BoltOPs）、CUDA graph 融合与调度变化，需真机核实。

### 1.1 每个 decode step 的全局阶段（与层数无关）

| # | 阶段 | 类型 | 备注 |
|---|---|---|---|
| G1 | `embed_tokens` 词表嵌入查表 | 独立 kernel | VocabParallelEmbedding |
| G2 | final HC mixer（combine_and_mix：分组 norm → down+inject GEMM → silu → up GEMM → gate-mix） | 5 个定制 kernel | `GatedResidual.combine_and_mix`，见 `hyperconnection.py` |
| G3 | `lm_head` 词表投影 GEMM | 独立 kernel | ParallelLMHead |
| G4 | logits / 采样（argmax 或 sampling） | 独立 kernel | LogitsProcessor |

全局合计 **8** 次 launch/step（推算）。

### 1.2 全注意力 QSA 层（10 层）——逐层展开

源码：`qwen4_exp/amd/qsa.py`（`Qwen4ExpQSAAttention.forward` / `_run_qsa`）、`indexer_qsa.py`。

| # | 阶段 | 类型 | 备注 |
|---|---|---|---|
| Q1 | `qkv_proj` 打包 Q/K/V/gate 投影 GEMM | 独立 kernel | QKVParallelLinear，一次 GEMM |
| Q2 | prepare 定制 op（norm / RoPE / gate / KV cache 写入） | **已融合（一个定制 op）** | `qwen4_exp_qsa_prepare_with_output`；条件开启（`use_fused_qsa_prepare` 且 indexer fused-prepare 可用） |
| Q3 | QSA 稀疏分页注意力（attend） | 独立 kernel | `qsa_sparse_paged_attention` |
| Q4 | `o_proj` 行并行 GEMM（+ AllReduce 通信阶段） | 独立 kernel（GEMM） | AllReduce 为通信集合通信，不计入设备 kernel |
| Q5 | indexer：QK 投影 GEMM | 独立 kernel | 检索 indexer 投影 |
| Q6 | indexer：head norm + RoPE | 独立 kernel | indexer 侧归一化 + 旋转 |
| Q7 | indexer：top-k 选择 | 独立 kernel | indexer token 选择 |
| Q8 | attn HC 块：norm → down+inject GEMM → silu → up GEMM → gate-mix | 5 个定制 kernel | `GatedResidual.mix` |
| Q9 | mlp HC 块：norm → down+inject GEMM → silu → up GEMM → gate-mix | 5 个定制 kernel | `GatedResidual.combine_and_mix`（combine 与 norm 已在 `hc_combine_norm` 内融合） |
| Q10 | MoE router GEMM | 独立 kernel | router logits（`mlp.gate`） |
| Q11 | MoE router top-k + 权重 renorm | 2 个 kernel | 选择 + 归一化 |
| Q12 | MoE experts：align / w1 gate_up GEMM / 激活乘 / w2 down GEMM / moe_sum | 5 个 kernel | 见 §1.4 |
| Q13 | shared expert：gate / up / 激活乘 / down 四个 GEMM | 4 个 kernel | Qwen3NextMLP |
| Q14 | shared gate sigmoid + 支路相加 | 2 个 kernel | 逐点门控 + residual 相加 |

单层合计 **31** 次 launch（推算）。

### 1.3 GDN 线性注意力层（30 层）——逐层展开

源码：`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`（`QwenGatedDeltaNetAttention`）。

| # | 阶段 | 类型 | 备注 |
|---|---|---|---|
| G1 | `in_proj_qkvz` 投影 GEMM | 独立 kernel | 打包投影 |
| G2 | `in_proj_ba` 投影 GEMM | 独立 kernel | 打包投影 |
| G3 | 门控 / post-conv prep | 独立 kernel | sigmoid 门控预备 |
| G4 | causal conv1d 短卷积状态更新 | 独立 kernel | short conv |
| G5 | 循环 gated-delta 状态更新（decode：recurrent packed decode） | 独立 kernel | BoltOPs 候选 `fused_recurrent_gated_delta_rule_packed_decode` |
| G6 | `out_proj` 行并行 GEMM | 独立 kernel | |
| G7 | attn HC 块（5 kernel） | 5 个定制 kernel | 同 Q8 |
| G8 | mlp HC 块（5 kernel） | 5 个定制 kernel | 同 Q9 |
| G9 | MoE router GEMM | 独立 kernel | 同 Q10 |
| G10 | MoE router top-k + renorm | 2 个 kernel | 同 Q11 |
| G11 | MoE experts 五阶段 | 5 个 kernel | 同 Q12 |
| G12 | shared expert 四 GEMM | 4 个 kernel | 同 Q13 |
| G13 | shared gate sigmoid + 相加 | 2 个 kernel | 同 Q14 |

单层合计 **30** 次 launch（推算）。

### 1.4 MoE block 内部阶段（routed experts，BF16 非量化）

源码：`vendor_patches/vllm_fl/ops/fused_moe/fused_moe.py`（`fused_experts_impl`）。单个 chunk（decode T=1 单 chunk）：

| # | 阶段 | 类型 | 备注 |
|---|---|---|---|
| M1 | `moe_align_block_size`（专家分组对齐 / token 排序） | 独立 kernel | |
| M2 | w1 打包 gate_up grouped GEMM → `cache1` | 独立 kernel（triton fused_moe） | gate/up 已打包进一次 GEMM |
| M3 | `silu_and_mul`（SiLU(gate)×up）→ `cache2` | 独立 kernel | 激活乘 |
| M4 | w2 down grouped GEMM → `cache3` | 独立 kernel（triton fused_moe） | |
| M5 | `moe_sum`（按 router 权重加权合并） | 独立 kernel | |

> 非量化 BF16 路径上没有额外激活量化 kernel；FP8/INT8 量化路径另有 quantize kernel（本模型不量化，不展开）。

### 1.5 PLE 层（1 层，自研）

源码：`ops/gfx906/src/ple/`（`ple_shortconv.hip`、`ngram_transfer.hip`、`ple_mtp.hip`）。阶段：ngram 查表 / 转移 → key/value 投影 → 三路归一（query/key/conv）→ 空洞短卷积。归一与短卷积当前为分段 HIP kernel。

### 1.6 Prefill 与 decode 的差异

| 维度 | decode（T=1） | prefill（T=2048） |
|---|---|---|
| GDN  recurrence | recurrent packed decode（G5） | `chunk_gated_delta_rule` chunk kernel（按块滚动） |
| QSA 注意力 | 单 token 稀疏 attend | 分页注意力覆盖整段 T |
| MoE grouped GEMM | M 维 = 1 | M 维 = T，分组 GEMM 一次覆盖整段 |
| 逐点 / norm kernel | grid 覆盖 1 token | grid 覆盖 T token；launch 次数通常不随 T 线性增长 |
| 结构 launch 量级 | 见 §1.7 | 与 decode 同量级（推算）；逐点融合进 grid，**prefill 实测 launch 数 N/A（未实测）** |

### 1.7 decode step launch 次数推算

```
10 × 31 (QSA) + 30 × 30 (GDN) + 8 (全局) = 1218 次 / step
```

- **推算值：约 1218 次 kernel launch / decode step（静态分析，非实测）。**
- 假设：TP2、BF16、非量化、无 sequence-parallel MoE、无 context-parallel；MTP drafter 未计入。若开启 MTP，drafter 一层约再增 ≈31 次 launch（推算）；实际以真机 profiler（如 rocProfiler / torch profiler）为准。
- 不确定性：后端回退路径、graph capture 把小 kernel 合并、集合通信与 elementwise 的融合都会改变实际计数。

---

## 2. 融合机会清单

> 每条五要素：**现状 / 融合方案 / 省什么 / 风险 / 是否已被 BoltOPs 覆盖**。收益列均为**解析推算**。

### C1. RMSNorm + RoPE 融合（Q/K 侧）

- **现状**：QSA 路径上 Q/K 先各过一次 RMSNorm，再各自做 RoPE；norm 输出先写 HBM，再被 RoPE 读回。GDN 侧由 `gdn_rmsnorm_gated` 覆盖。
- **融合方案**：head_dim 维 RMSNorm 与 partial-NeoX RoPE 合入同一 kernel：归一化后在寄存器内直接旋转，不落盘 norm 中间量。
- **省什么**：每层 QSA 省 2 次 launch（Q、K 各 norm+rope 合一）；消除 norm 后 Q/K 中间张量的一次写+读往返。
- **风险**：低。只改 elementwise / 旋转，不动 GEMM 形状与权重；RoPE 半维旋转边界需对拍。
- **BoltOPs 覆盖**：部分覆盖。`third_party/boltops/boltops/step4_dsa/triton/norm_rope.py` 为 indexer norm+RoPE 融合；`fla/gdn/__init__.py` 导出 `gdn_rmsnorm_gated`；无通用 QSA Q/K 的 RMSNorm+RoPE 内核，需移植适配。

### C2. QKV 三合一投影 + 拆分

- **现状**：QSA 已用 QKVParallelLinear 把 Q/K/V(+gate) 打包成一次 GEMM，拆分只是视图 / 步幅操作；GDN 投影拆分由 `gdn_qkvzba_split` 承担。
- **融合方案**：无需新写 kernel；保持打包 GEMM，拆分留在视图层。
- **省什么**：无额外 launch 可省；避免三次独立投影 GEMM 已是现状。
- **风险**：无。
- **BoltOPs 覆盖**：已覆盖。GDN 侧 `gdn_qkvzba_split`；QSA 侧打包 GEMM 为 vLLM 既有封装。

### C3. MoE 专家 gate+up 投影融合

- **现状**：FusedMoE 的 w1 已是打包 gate_up 权重，一次 grouped GEMM 同时产出 gate 与 up；BoltOPs `fused_experts` 同款打包 w1。
- **融合方案**：无需新写 kernel；保持打包投影。
- **省什么**：无额外 launch 可省；gate/up 两次投影合一已是现状。
- **风险**：无。
- **BoltOPs 覆盖**：已覆盖。vLLM FusedMoE 打包 gate_up；BoltOPs `fused_moe` 同款。

### C4. SiLU(gate) × up（SwiGLU）激活融合

- **现状**：w1 GEMM 后单独跑一次 `silu_and_mul`：先写 `cache2` 再被 w2 GEMM 读回；shared expert 同样有一次激活乘。BoltOPs 的 gated activation 仍是独立内核，未跨 GEMM 融合。
- **融合方案**：把 SiLU(gate)×up 折进 w1 GEMM 的 epilogue（或 w2 GEMM 的 prologue），寄存器内完成激活乘，消除 `cache2` 中间张量往返。
- **省什么**：每个 MoE 层省 1 次 routed 激活 launch + 1 次 shared 激活 launch；消除激活中间张量的写+读往返。
- **风险**：中。epilogue 融合受 GEMM tile / 累加器布局约束；若不改 GEMM，也可先做独立 silu_mul 合并版，数值需对拍 BF16。
- **BoltOPs 覆盖**：未覆盖。`fused_moe/triton/moe_activation.py` 提供独立 gated silu/gelu 内核，未与前后 GEMM 融合。

### C5. 残差累加 + RMSNorm 融合

- **现状**：HC 的 combine（残差加）在 attn HC 的 `mix` 路径上是独立 kernel，随后再接分组 RMSNorm；mlp HC 的 `combine_and_mix` 路径已有 `hc_combine_norm` 把 combine+norm 合一。
- **融合方案**：把残差加与下一个分组 RMSNorm 合一：归一化前先把支路残差累加进主状态，寄存器内完成归一化。
- **省什么**：每层 attn HC 省 1 次 launch（combine 与 norm 合一）；消除残差流临时副本往返（被消除的是 combine 后落盘的临时副本，非持久 HC 多流状态）。
- **风险**：低-中。涉及多流 HC 状态累加顺序，需保证 delayed combine 语义不被破坏。
- **BoltOPs 覆盖**：部分覆盖。`hc_combine_norm` 为 q4main 自研 `ops/hc` 内核（非 BoltOPs）；BoltOPs 无对应通用 residual+norm 融合。

### C6. MoE 路由 top-k + 专家重排 / 对齐融合

- **现状**：router GEMM → top-k/renorm → `align_block_size` / token-permute 为分段内核；对齐排序独立 launch。
- **融合方案**：把 top-k 选择结果直接生成专家分组后的 token 顺序 / 对齐表，省掉独立 align/permute 往返。
- **省什么**：每个 MoE 层保守省 1 次 align / 重排 launch；消除 permute 中间张量往返（permute 形状随 topk / 专家分布变化，字节数 N/A（未实测））。
- **风险**：中。重排与分组块大小（BLOCK_SIZE_M）对齐耦合，改动需覆盖 padding 与无效专家分支。
- **BoltOPs 覆盖**：未覆盖。BoltOPs fused_moe 的 align_block_size 仍为独立阶段。

### C7. PLE 分组归一 + 空洞短卷积融合

- **现状**：PLE 自研路径：分组归一（norm_query / norm_key / norm_conv）与空洞短卷积（shortconv）为分段 HIP 内核；仅 1 个 PLE 层。
- **融合方案**：把分组归一折进短卷积 kernel 入口，卷积窗口读取前在寄存器内完成归一化。
- **省什么**：每个 PLE 层省 1 次 norm launch；消除 norm 后卷积输入中间量往返（字节随 PLE embed 维度而定，N/A（未实测））。
- **风险**：中。短卷积为 dilation=ngram 的分组卷积，归一化维与卷积分组需对齐；仅单层，影响面小。
- **BoltOPs 覆盖**：未覆盖。PLE 为 q4main / ops 自研，BoltOPs 无对应内核。

### C8. KV cache 写入 + RoPE 融合（decode）

- **现状**：QSA 的 prepare 定制 op 已在同一内核内完成 norm/RoPE/gate 与 K/V cache 写入（条件开启）；GDN 为循环状态、无 KV cache。非融合回退路径上 K/V 写 cache 与 RoPE 分离。
- **融合方案**：在未开启 prepare 的回退路径上，把 K/V cache 写入与 RoPE 末端合一；保持主路径现状。
- **省什么**：条件性省 1 次 KV 写往返；主路径已融合，收益取决于回退路径占比（N/A（未实测））。
- **风险**：低-中。cache 写入与 slot_mapping 绑定，需保证并发写无覆盖。
- **BoltOPs 覆盖**：部分覆盖。QSA prepare 为 vLLM / q4main 定制 op；BoltOPs 无独立 KV-write+RoPE 内核。

### C9. AllReduce + 残差累加（TP2 通信侧，非算子融合）

- **现状**：o_proj / 行并行 GEMM 后接 AllReduce，残差累加在后续 HC 支路；通信与逐点累加未显式重叠。
- **融合方案**：调度层把 AllReduce 与残差 / HC 累加重叠（stream / 计算-通信 overlap），**不属于单 kernel 算子融合**。
- **省什么**：隐藏通信延迟，不减少设备 kernel launch 数；收益为延迟项，launch 计数 N/A（未实测）。
- **风险**：中-高。通信正确性与 TP 同步语义敏感，需真机验证不串 rank。
- **BoltOPs 覆盖**：未覆盖。属通信调度范畴，BoltOPs 算子库不涉及。

---

## 3. 收益推算表（解析模型，脚本可复算）

> 数据由 `acceptance/fusion/fusion_analysis.py` 生成；prefill T=2048、decode T=1、BF16。“消除中间量”= 被融合消除的张量字节（推算）；“HBM 往返”= 写一次 + 读一次 = 2×字节（推算）。所有数字**未实测**，真机收益以 profiler 为准。

| 排名 | ID | 候选 | 省 launch/step（推算） | 消除中间量 MiB（prefill，推算） | HBM 往返字节（推算） | BoltOPs 状态 | 风险 |
|---|---|---|---|---|---|---|---|
| 1 | C5 | 残差累加 + RMSNorm 融合 | 40 | 32.00 | 67,108,864 | 部分覆盖（自研 hc_combine_norm，attn 路径待推广） | 低-中 |
| 2 | C1 | RMSNorm + RoPE 融合（Q/K 侧） | 20 | 18.00 | 37,748,736 | 部分覆盖（需移植到 QSA 主路径） | 低 |
| 3 | C4 | SiLU(gate) × up（SwiGLU）激活融合 | 80 | 9.00 | 18,874,368 | 未覆盖（需自研 epilogue/prologue 融合） | 中 |
| 4 | C6 | MoE 路由 top-k + 专家重排 / 对齐融合 | 40 | 0.00 | 0 | 未覆盖（需自研路由-重排融合） | 中 |
| 5 | C7 | PLE 分组归一 + 空洞短卷积融合 | 1 | 0.00 | 0 | 未覆盖（自研 PLE 内核内融合） | 中 |
| 6 | C2 | QKV 三合一投影 + 拆分 | 0 | 0.00 | 0 | 已由 BoltOPs / vLLM 封装覆盖，无需自研 | 无 |
| 7 | C3 | MoE 专家 gate+up 投影融合 | 0 | 0.00 | 0 | 已由 BoltOPs / FusedMoE 覆盖，无需自研 | 无 |
| 8 | C8 | KV cache 写入 + RoPE 融合（decode） | 0 | 0.00 | 0 | 部分覆盖（主路径已融合，回退路径待评估） | 低-中 |
| 9 | C9 | AllReduce + 残差累加（TP2 通信侧） | 0 | 0.00 | 0 | 未覆盖（通信调度项，非算子侧） | 中-高 |

> 排名为静态启发式（收益 / 风险），非实测排序；脚本打分逻辑见 `fusion_analysis.py::rank`。

### 3.1 中间量字节明细（prefill T=2048，推算）

| 张量 | 形状 | 字节 |
|---|---|---|
| Q | [T, 16, 256] | 16,777,216 |
| K | [T, 2, 256] | 2,097,152 |
| routed 激活 `cache2` | [T, topk=8, N/2=256] | 8,388,608 |
| shared 激活 | [T, Ns/2=256] | 1,048,576 |
| HC 多流状态（C5 临时副本口径） | [T, HC×H=8192] | 33,554,432 |

---

## 4. 优先级排名与前三建议

### 4.1 综合排名（收益 / 风险比，推算）

1. **C1 RMSNorm + RoPE（Q/K 侧）**：风险最低、融合边界干净，先做收益 / 风险比最高。
2. **C4 SwiGLU 激活融合**：省 launch 最多（80/step），但受 GEMM 布局约束，风险中等。
3. **C5 残差累加 + RMSNorm**：已有 `hc_combine_norm` 范式可推广，改动面集中。

> 脚本启发式排名把 C5 列第 1（其中间量口径偏大），建议落地顺序按“风险从低到高”：**C1 → C4 → C5**。

### 4.2 前三建议（文件级改动点，不写代码）

**① 先做 C1：RMSNorm + RoPE（Q/K 侧）**
- 建议先做原因：只动 elementwise / 旋转，不碰 GEMM 与权重；每层 QSA 省 2 次 launch，10 层合计 **20 次 launch/step（推算）**；消除 Q/K 中间量合计 **18.00 MiB（prefill，推算）**，对应 HBM 往返 **37,748,736 B（推算）**。
- 需要改哪里（文件级）：
  - `vendor_patches/vllm/models/qwen4_exp/amd/qsa.py`：prepare op 内 norm/RoPE 段的调用点；
  - `vendor_patches/vllm/models/qwen4_exp/amd/indexer_qsa.py`：indexer 侧 norm+RoPE 对照；
  - 可参考 `third_party/boltops/boltops/step4_dsa/triton/norm_rope.py` 的融合实现（只读引用，不改动 vendor）。
- 前置：在 CPU 做 norm / RoPE 前后对拍（BF16）；真机 profiler 复核 launch 与 HBM 往返。

**② 再做 C4：SwiGLU 激活融合**
- 建议原因：省 launch 最多，**80 次 launch/step（推算）**（routed + shared 各 40 层）；消除激活中间量合计 **9.00 MiB（prefill，推算）**，HBM 往返 **18,874,368 B（推算）**。
- 需要改哪里（文件级）：
  - `vendor_patches/vllm_fl/ops/fused_moe/fused_moe.py`：`silu_and_mul` 调用点（M3）；
  - routed experts 与 shared expert 两条激活路径；
  - 若走 epilogue 融合，需触达 grouped GEMM kernel 调用边界（`invoke_fused_moe_triton_kernel`），属中风险改动。
- 前置：先评估独立 silu_mul 合并版的数值对齐；epilogue 方案需真机 tile 布局验证。

**③ 然后做 C5：残差累加 + RMSNorm**
- 建议原因：复用已有 `hc_combine_norm` 范式，把 attn HC `mix` 路径上的独立 combine / norm 推广合一；**40 次 launch/step（推算）**，消除临时副本 **32.00 MiB（prefill，推算，临时副本口径）**，HBM 往返 **67,108,864 B（推算）**。
- 需要改哪里（文件级）：
  - `vendor_patches/vllm/models/qwen4_exp/amd/model.py`：HC `mix` / `combine_and_mix` 调用顺序；
  - 自研 HC 定制 op（`ops/hc` 对应内核）的推广接线；本报告边界内不改动其源码。
- 前置：核对 delayed combine 语义；多流状态累加顺序对拍。

---

## 5. 已由 BoltOPs 覆盖 / 无需自研分栏

| 候选 | 覆盖情况 | 启用前置条件（若要走 BoltOPs 后端） |
|---|---|---|
| C2 QKV 三合一投影 + 拆分 | GDN `gdn_qkvzba_split` 已覆盖；QSA 打包 GEMM 为 vLLM 封装 | 见下方“BoltOPs 启用前置” |
| C3 MoE gate+up 投影 | FusedMoE 打包 gate_up；BoltOPs `fused_experts` 同款 | 见下方“BoltOPs 启用前置” |

### 5.1 BoltOPs 已原生融合算子核实（源码存在性）

在 `third_party/boltops/` 内核实存在：

- **MoE**：`fused_moe` / `fused_experts`（`boltops/fused_moe/`）。
- **GDN 四算子**（`boltops/fla/gdn/__init__.py` `__all__`）：`fused_recurrent_gated_delta_rule_packed_decode`、`chunk_fwd_o`、`recompute_w_u_fwd`、`gdn_qkvzba_split`；另含 `gdn_fused_gating`、`gdn_rmsnorm_gated`、`chunk_gated_delta_rule_fwd_h`、`fused_sigmoid_gating_delta_rule_update`。
- **attention 融合**：`boltops/fa/`（decode / extend / unified attention）、`boltops/qsa/`、`boltops/sparse_gqa/`。
- **norm/RoPE**：`step4_dsa/triton/norm_rope.py`（indexer norm+RoPE 融合）。

> 说明：vendor 副本内**未发现**独立通用的 `fused_rms_norm` 内核；GDN 侧归一化由 `gdn_rmsnorm_gated` 承担，通用 residual+norm 融合不在 BoltOPs 内。

### 5.2 BoltOPs 启用前置条件（现状）

- **默认关**：q4main 选择器 `runtime/q4runtime/boltops_dispatch.py` 环境变量 `Q4_MOE_BACKEND`；未设置 / 空 / `default` 解析到原 vllm_fl 路径，**不导入 boltops**；显式 `Q4_MOE_BACKEND=boltops` 才解析到 BoltOPs；其他值 fail closed。
- **生产链路未接线**：GDN 四算子已在 q4main 选择器登记（默认关映射），但**尚未接到生产 GDN 调用点**；生产 vllm_fl GDN 补丁在另一仓，需后续 patch 把对应 `CachedOp` / dispatch 接到 BoltOPs 实现（见 `acceptance/reports/boltops_integration.md` §3.3）。
- **registry**：`vllm_fl/dispatch/registry.py` 为 OpRegistry；生产侧把 `CachedOp` 解析到 BoltOPs 是后续 patch，当前不启用。
- **gfx936 调优**：BoltOPs fused_moe 在 gfx936 上对 E256/N512/K2048/topk8 的 TP2 形状**无专项 autotune 配置**，上线前需真机窗口选优（见 boltops_integration.md §4）。

---

## 6. 待真机验证项

1. **decode step 实际 launch 次数**：本报告推算 ≈1218 次/step；需 rocProfiler / torch profiler 在 gfx936 真机计数，区分 GEMM / 逐点 / 集合通信。
2. **各候选真实 HBM 往返与中间量峰值**：所有字节数为解析推算；需真机显存 / 带宽采样核对，确认不突破 0.388 GiB 中间张量峰值与 48.208 GiB 预算。
3. **C4 epilogue / prologue 融合可行性**：grouped GEMM tile 布局、累加器复用需真机 kernel 验证。
4. **BoltOPs 后端数值与性能**：BF16 权重 / 激活对拍、gfx936 HSACO 编译与专项 autotune（当前 HSACO 离线未通，待真机）。
5. **Prefill launch 结构**：chunk kernel / 分页注意力在 T=2048 下的实际 launch 数与逐点融合情况，N/A（未实测）。
6. **C9 通信-计算重叠**：TP2 AllReduce 与残差累加重叠的正确性与延迟收益，需真机多卡验证。

## 7. 复算方式

```bash
# 在云主机 / 任意 CPU 环境，纯 python3，无 torch 依赖
cd acceptance/fusion
python3 fusion_analysis.py --json fusion_analysis.json --markdown fusion_table.md
# 输出摘要：候选总数、已覆盖 / 部分覆盖 / 未覆盖条数、前三建议与推算收益
```

- 输入形状参数集中在 `fusion_analysis.py` 顶部常量（H / L / E / topk / N / NH / KV / head_dim / TP / HC 等），可改参复算。
- 机读结果：`acceptance/fusion/fusion_analysis.json`；报告表：`acceptance/fusion/fusion_table.md`。
