# 三档性能预测：Qwen4-35B-A3B 解码（BW1000/gfx936，TP2，BF16，单用户）

- 仿真入口：`qwen4_graph.py`；预算明细：`latency_budget.md/json`；搜索空间：`search_matrix.py`。
- 速度口径：**单用户 decode tok/s** 与 **TP2 聚合 tok/s** 分开统计；**MTP 草稿 token 不计入生成速度**，接受率另列。
- 全部效率档位为**解析推算**；唯一实测锚点见 `latency_budget.md §5/§6`。峰值 HBM 带宽 N/A，带宽达成率以 G4 大矩阵 GEMV 代理上界 1191.94 GB/s 为分母（非峰值）。

## 1. 三档假设与结果

| 档位 | GEMM MFU | 单次 launch | 有效 HBM 带宽 | 带宽达成率(vs 1220 实测) | 通信重叠 | persistent | HIP Graph | 单用户 tok/s | TP2 聚合 tok/s | 单 token 耗时 |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| 保守 conservative | 0.20 | 8 µs | 450 GB/s | 36.9% | 否 | 否 | 否 | **57.54** | 115.08 | 17.379 ms |
| 典型 typical | 0.35 | 5 µs | 750 GB/s | 61.5% | 部分 | 否 | 是 | **88.08** | 176.16 | 11.354 ms |
| 理想 ideal | 0.50 | 3 µs | 1050 GB/s | 86.1% | 是 | 是 | 是 | **127.75** | 255.49 | 7.828 ms |

> 带宽锚点：BoltOPs 官方实测 1.22 TB/s（ceiling 1.35 TB/s，90% 达成）；G4 大矩阵 GEMV 代理 990.53/1191.94 GB/s 交叉印证。MoE 耗时取 §0 实测 M-µs 表（draft M=1 + verify M=4，接受 2.25 折算 2.73 ms），不用 245 TFLOPS 解析值。

> 聚合吞吐 = 单用户 ×2（TP2 两张卡，理想线性放大；未计入跨卡负载不均衡与批处理扩容收益）。
> 带宽档位锚点：G4 perf.json gemv 990.53 / 1191.94 GB/s（大矩阵代理，非峰值）；当前生产 `moe_M1` 实测有效 1.60 GB/s，说明现内核处于 launch/延迟受限，三档带宽均假设已完成 MoE 融合/persistent 化，未达成前不适用。

### 1.1 MoE 实现档位对单用户 tok/s 的影响（typical 档，其余假设不变）

| MoE 档 | 路径 | MoE 耗时 | 单 token 合计 | 单用户 tok/s |
|---|---|---:|---:|---:|
| T1 自研 DUMMA | `gemm_dumma.hip`，VGPR 243 / 占用 30% | N/A（无实测 µs） | N/A | N/A |
| T2 Triton HCU（生产默认） | vllm_fl → Triton/FlagGems | N/A（无实测 µs） | N/A | N/A |
| T3 海光官方库 | hipBLAS/BoltOPs，§0 实测表 M=1/4 | 1.906 ms | 11.354 ms | 88.08 |

> T1 受 VGPR 243 占用率压制（roofline §4.2）；T3 表为上游官方实测、不含 JIT/routing/shuffle；T2 为生产正式路径，其 MoE µs 待真机补测。T1/T2 未给估算冒充实测。

## 2. 100 tok/s（10 ms/token）诚实判定

**结论：保守档 57.54 tok/s、典型档 88.08 tok/s，均不可达 100；仅理想档（127.75 tok/s）越过 100，且要求三条腿同时成立。**

- 保守 17.38 ms、典型 11.35 ms 超 10 ms SLO；理想 7.83 ms 留 2.17 ms 余量。
- 对照当前生产实测锚点（G4 `moe_M1` 1.60 GB/s、裸 launch、无图捕获），现状态距三档均有显著距离，**现状下不可达 100 tok/s**。
- **v0 锚点对照**（`perf_budget_v0.md`，优化后上界模型）：保守 10–25、典型 190–225、理想 ~250 tok/s。分歧集中在 launch/通信假设：v0 假设 HIP Graph 后 launch ≤0.8 ms/步，本模型典型档 launch 6.09 ms；v0 单步 8.87 ms 为算子全部到位后的上界，本模型未假设该水平。以本模型为准，差异来源见 `latency_budget.md §1.2`。

### 三条腿判据（100 tok/s 必须同时成立，缺一即跌回典型档以下）

1. **GDN/QSA 实测耗时可控**：30 层 GDN + 10 层 QSA 的投影/状态/KV 流实测不超预算；当前仅有带宽模型估算，真机 µs N/A。
2. **MTP 接受率 ≥ 2.0**（v0 口径）：MoE 折算耗时随接受率下降（现按 2.25 折算 1.906 ms）；接受率掉到 1.5 以下，MoE 单项即破 2.86 ms。本模型接受率 N/A，待真机。
3. **persistent kernel 把 launch 开销压下去**：1218 次/step 下单次平均 < 8.21 µs（预算表 §4）；配合 HIP Graph 与逐元素融合。

> 保守档不假设三条腿全最优：launch 8 µs、无通信重叠、无 persistent、带宽 450 GB/s，如实给 54.94 tok/s。

### 要达到 100 tok/s 需要的改动（硬条件）

1. **HIP Graph 捕获/重放必需**：裸 launch 不满足 <8.21 µs/launch。
2. **persistent + grouped GEMM 融合**：把 MoE/投影 kernel 占用率与有效带宽压到理想档（1050 GB/s 达成率 86%）。
3. **通信-计算重叠**：80 次 AllReduce 藏入临界路径；否则典型 +0.80 ms、保守 +1.60 ms。
4. **逐元素融合**：RMSNorm/SiLU/residual 合并，减少独立 launch 与中间张量往返。
5. **N-gram 侧流预取流水**：禁止逐层串行 PCIe 往返（预算表 §3）。
6. 待补实测：GDN/QSA 真机 µs、decode 逐元素吞吐、4 KiB 小消息 RCCL 延迟、MTP 接受率、T1/T2 MoE µs。

### 退化路径

- 无 HIP Graph（裸 launch 8–20 µs）：仅 launch 9.74–24.36 ms，**直接超 SLO**。
- 通信不重叠：典型 +0.80 ms，保守 +1.60 ms。
- MTP 接受率 < 2.0：MoE 折算耗时回升，理想档余量被吃掉。

## 3. MTP 与有效吞吐（接受率单列）

- MTP：1 层、3 草稿位置；验证成本在预算表 #14 单列 **4.0 ms 占位（N/A）**，**不计入上表生成速度**。
- 本模型 MTP 草稿接受率 **N/A（未实测）**；参考值（不可直接搬）：vLLM B300 FP8 平均接受 2.25 token/步、每步验证 4 positions ≈ 4 ms。
- 若实测平均接受 `a` token/步，有效吞吐粗估 ≈ 单用户 tok/s × (1 + a)，但验证 kernel 耗时需从临界路径扣减；待真机接受率数据回填。
- 搜索矩阵中 `mtp_drafts=1/2/3` 因激活超 0.388 GiB 上限被淘汰（见 `search_results.json`）；若要带 MTP 上线，须先重估每草稿位置激活占用并压缩中间张量。

## 4. 聚合吞吐说明

- 上表聚合为 TP2 双卡线性放大；未建模批处理（多序列 decode 摊薄 launch 与权重流）。
- 批处理扩容后，权重流按 batch 复用权重、launch 数不随 batch 线性增长，聚合 TGS 有上行空间；本专项单用户口径下不给批处理预测。
