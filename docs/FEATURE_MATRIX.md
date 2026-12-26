# FEATURE_MATRIX — 功能与开关状态矩阵

> 更新时间：2026-12-26。本矩阵区分五类状态：**生产默认启用**、**已验证候选（未默认启用）**、**默认关闭/实验候选**、**已证伪或冻结（禁止生产开启）**、**未完成**。源码默认值以 `tools/serve_tp2_decode.sh` 与 tag `v0.1.0-rc.1` 的 `runtime/mono_runtime/config.py` 为准。

## 1. 生产基线默认启用（已验证）

| 能力 | 关键配置 / 开关 | 当前状态 | 说明 |
| --- | --- | --- | --- |
| BF16 TP2 双卡推理 | `--dtype bfloat16 --tensor-parallel-size 2` | 生产默认启用 | 正式基线 **127.683 TPS**（7.832 ms/token）；MTP K=2（见下方 MTP 行说明） |
| BF16 权重 + FP32 GDN 状态 | 模型加载与 GDN state 配置 | 生产默认启用 | 路线不依赖 INT8/FP8 量化 |
| GDN Triton decode 内核 | `VLLM_GDN_DECODE_KERNEL=triton` | 生产默认启用 | 固定 decode 算术路径以保证与 prefill/参考的跨模式 token 一致性 |
| FULL_DECODE_ONLY Graph 捕获 | `VLLM_FL_HYGON_GRAPH=1`，`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]}'` | 生产默认启用 | 注：早期 `release/prod_config` JSON 曾写 `enforce_eager: true`，历史问题已在发布说明记录；线上实际用 FULL_DECODE_ONLY |
| Split-K GEMV（decode 与 prefill） | `Q4_GEMV_SPLITK=1`、`Q4_GEMV_SPLITK_PREFILL=1` | 生产默认启用 | `tools/serve_tp2_decode.sh` 默认开启；`Q4_GEMV_SPLITK_CG` 为原生产路径组成 |
| QSA decode top-k / GDN sigmoid norm | `Q4_QSA_DECODE_TOPK=1`、`Q4_GDN_SIGMOID_NORM=1` | 生产默认启用 | 脚本默认导出 |
| NUMA 绑核与内存策略绑定 | `tools/cluster_shim/q4_runtime_numa.py`（`Q4_RUNTIME_NUMA` 默认开，`0` 可关） | 生产默认启用 | 按 HCU PCI 节点绑定本节点 CPU 与内存，支持 `compat-verify` 不二次叠加；`attn_build` 与 rank 偏斜显著下降 |
| Host / Head / GDN 快路径 | `q4_host_fast.py`（prepare_inputs / embedding 快路径）、`q4_head_fast.py`（lm_head Triton tile `BM16/BN32/BK256`）、`q4_gdn_fast.py`（zeros→empty）、`copy_` 黑名单优化 | 生产默认启用（main 的 cluster_shim 注入层） | 历史贡献见 `evidence/20261220/`；不改变数值计算顺序 |

> **MTP 配置差异提示**：2026-12-26 正式生产快照（127.683 TPS）使用 **MTP K=2**；而仓库 `main` 上的 `tools/serve_tp2_decode.sh` 脚本对 `Q4_MTP_TOKENS` 的 `case` 仅允许 `0` 或 `1` 且默认 `1`（K=1），并且早期文档注明 `mtp_accept_v3.json` 的 2.77× 预测加速未作交付依据。以实际快照启动参数与验收报告为准。

## 2. 已验证候选（全模型验证通过，未默认启用）

| 能力 | 开关 / 环境变量 | 实测结果 | 默认与回滚 |
| --- | --- | --- | --- |
| Dense GEMV `mode=4` 无损 Dispatch | `Q4_GEMV_SPLITK_SO=<libgemv_opt_r3.so>`、`Q4_GEMV_OPT_MODE=4`、`Q4_GEMV_SPLITK_FUSED=1`、`Q4_GEMV_SPLITK_CG=1` | 全模型 A/B/A：**132.179 / 132.148 TPS** vs 127.381 / 127.377，`reference_exact`/`repeat_exact`/`gate_sweep`/跨请求隔离全过 | **默认未启用**；移除上述 4 个 env 重启即回滚。仅命中 `M<=4` 与支持 `rs` 的特定 shape，其他回落原内核 |
| 早先 host-opt 线快路径（部分已合并 main） | `q4_meta_fast.py` v2、`q4_input_fast.py`（host lookahead / metadata input 快路径） | 阶段分支记录 111.900 TPS（2026-12-25 P0 口径） | 按各分支说明启用；与主基线对照需同窗 A/B |

## 3. 默认关闭 / 实验候选（`Q4_MONO_*` 等运行时开关）

下列开关在 `runtime/mono_runtime/config.py`（tag `v0.1.0-rc.1`）中默认值为 `False`（除独立运行时内部 Graph `Q4_MONO_GRAPH` 在 Mono Runtime 已启用前提下默认为 True）：

| 开关 | 默认值 | 实测结论 / 风险说明 | 回滚 |
| --- | --- | --- | --- |
| `Q4_MONO_RUNTIME` | `0`（False） | Mono Runtime 总入口；开启后整体进入集成候选运行时 | `Q4_MONO_RUNTIME=0` |
| `Q4_MONO_LAYER_ENTRY` | `0` | 完整模型 Layer Entry moe-only + Host AR 实测净收益仅约 **0.8%**，默认关闭 | `Q4_MONO_LAYER_ENTRY=0` |
| `Q4_MONO_TP_COMM` | `rccl` | 设为 `hostar` 可启用 Host AR；独立 40 层 Graph 净回收约 0.78 ms/step，但全模型两轮成绩波动，稳定性未认定 | `Q4_MONO_TP_COMM=rccl` |
| `Q4_MONO_COMM_GUARD` | `0` | Host AR 超时/错误守护（`hostar_guard.py`）；后台 5 ms 轮询错误页，超时全 Rank 同步 fail-closed，**禁止单 Rank 切 RCCL** | `Q4_MONO_COMM_GUARD=0`（或退出候选进程） |
| `Q4_FUSE_QSA_HC_PREP` | `0` | QSA HC→prepare 跨模块融合：已修复逐位一致，但净收益极小，明确不再投入打磨 | `Q4_FUSE_QSA_HC_PREP=0` |
| `Q4_DISPATCH_M3` | `0` | Dispatch M3 候选；配置声明与 `Q4_GDN_GEMM_FAST`（GDN 形状）、`Q4_HC_SILU_EPI`（M=3 HC down）存在冲突声明 | `Q4_DISPATCH_M3=0` |
| `Q4_HEAD_ARGMAX_FUSED` | `0` | 融合 Head Argmax 候选；与 `Q4_MTP_DRAFT_WHOLE` 互斥（草稿 head 重叠冲突） | `Q4_HEAD_ARGMAX_FUSED=0` |
| `Q4_MTP_DRAFT_WHOLE` | `0` | 草稿 whole-step 候选；与 `Q4_HEAD_ARGMAX_FUSED` 互斥 | `Q4_MTP_DRAFT_WHOLE=0` |
| `Q4_HC_INJ_PACK` / `Q4_AR_INPLACE` | `0` | 零拷贝 / 原地 AR 相关候选；需各自门禁验收 | 对应 env 置 `0` |
| `Q4_MONO_M` / `Q4_MONO_LAYERS` | `3` / `40` | Mono Runtime 测试层形状/层数参数（非吞吐开关） | 恢复默认 |

## 4. 已证伪或冻结（禁止作为生产优化开启）

| 项目 | 证据结论 | 处置 |
| --- | --- | --- |
| **Gate-1 attention HC 融合** | 全模型验证 `exact`（逐位一致性）失败 | **已冻结**，禁止生产开启 |
| **`Q4_GDN_AB_STRIDED` / runL GDN builder 快路径** | `reference_exact=false`、`repeat_exact=false`（首差 token [3,4,3,3]） | 分支 `q4/tp2-runtime-numa-runK` 已明确标注 runL **禁止开启**；config.py 中 `Q4_GDN_AB_STRIDED` 默认 False |
| **MoE 去除 shuffle / 直读打散 `uint4` 合并访存系列候选**（`ns_s1`、`ns_pb`、`ns_both` 等 4 组） | 虽逐位精确，但 M=3 从 148.60 µs/层退化至 ~182 µs/层（39 层倒退近 +1.97 ms），破坏 HBM 合并访存 | **死路留档**，补丁仅作反面教材保存于 `evidence/20261226_gemv_moe_p0/patches/` |
| MoE `s_sleep` 调优 barrier 自旋 | 4.01 µs vs 原 1.50 µs，变慢 | 否决 |
| GEMV Round-3 `mode=5` (UB8) 与 `mode=6–13`（LDS 共享 A / 持久网格） | 逐位精确但寄存器压力或 barrier 开销导致全面变慢 | 不采用，选定 `mode=4` |
| QSA 短上下文直通 | `reference_exact=false` | 否决 |
| HC HIP 早期候选 | `reference_exact=false` 且仅 ~47 TPS | 否决 |
| `NCCL_PROTO=LL/ALGO=Ring`、追加 copy 黑名单 | 无收益（110.699 / 107.112 tok/s） | 否决 |
| 自写 Triton argmax 替代 torch.max | 166 µs vs torch.max 65 µs，更慢 | 否决 |

## 5. 未完成（下一阶段交付门禁）

- Mono Runtime 完整模型 FULL Graph 生产统一验收与端到端稳定正收益证明（不能拿独立 Graph 净回收代替）。
- 完整模型多 Rank 故障注入（Host AR 超时断连后双 Rank 一致停止、不产生半挂死）、动态 INV 门禁、MTP rollback 全场景验证。
- GEMV `mode=4` 从候选并入默认生产配置前的长期稳定性与回归验收。
- 多并发吞吐与严格并发逐位一致性（当前靠 `--max-num-seqs 1` 规避并发 near-tie 分叉）。
- 200 TPS 目标（保持 BF16，未达成）。
