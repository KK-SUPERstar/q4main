# C06 性能候选配置与回退方案（gfx936 / BW1000，Qwen4-35B-A3B，TP2）

- 配套模型：`acceptance/reports/roofline_model.md`；机器可读候选集：`acceptance/perf_candidates/`。
- 口径：下列**预期收益方向**为规划判断，**不承诺数值**；所有吞吐/TTFT/带宽/显存峰值均以真机实测为准，未实测项标 **N/A（未实测）**。
- 边界：本专项只产出候选与回退；不申请 GPU/DCU、不加载正式权重、不进入产品代码路径。

## 0. 基线配置（已验证启动口径，来自 `acceptance/g0g9/serve_config.py`）

| 旋钮 | 基线值 | 说明 |
|---|---|---|
| tensor_parallel_size | 2 | TP2 |
| dtype | bfloat16 | Qwen4Exp QSA 仅允许 BF16 |
| gpu_memory_utilization | 0.95 | 门槛 60.781 GiB；预算合计 48.208 GiB，余量 12.573 GiB |
| enforce_eager | True | 当前无 CUDA/HIP graph 池 |
| max_model_len | 4096 | |
| max_num_seqs | 128 | vLLM 默认 |
| max_num_batched_tokens | 2048 | vLLM 默认 |
| KV block_size | 16 | vLLM 默认 |
| MoE backend | vllm_fl（CachedOp → Triton/FlagGems dispatch） | `QWEN4_MOE_FAST=1` 等环境变量开启快速路径 |
| MTP | 1 层 drafter（配置存在；投机解码开关/草案长度按真机验证） | |
| GDN 递归态 dtype | float32（config `mamba_ssm_dtype`） | |
| Engram/PLE | device-resident，0.90 GiB/卡（待真机） | |

## 1. 候选集（每个均可独立切换，含可控回退）

> 机器可读：`acceptance/perf_candidates/C06-01_moe_backend.json` … `C06-09_*.json`，索引 `index.json`。

### C06-01 MoE backend：vllm_fl 默认 vs BoltOPs `fused_experts`

- **改动点**：MoE 分组 GEMM 后端在 vLLM `vllm_fl` dispatch（Triton/FlagGems，默认）与 BoltOPs 已调优 `fused_experts`（gfx936 BF16，E256/N512/K2048/topk=8 有官方锚点）之间切换。
- **预期收益方向**：decode/prefill MoE 分组 GEMM 从朴素/参考实现转向矩阵核优化内核，改善权重流下的算子效率；收益大小 **N/A（未实测）**。
- **风险**：BoltOPs 形状覆盖为精确 K=2048/topk=8，其他 K/topk 复用未验证；数值对齐须逐参数核对；backend 路由与 CachedOp 生命周期需回归。
- **回退方式**：切回 vllm_fl 默认 dispatch。
- **回退判定条件**：任一项命中即回退——(a) 数值超差超过门禁 atol/rtol；(b) gfx936 验收记录 `correct/stable/perf_ok` 非真；(c) 真机 decode 吞吐不高于基线；(d) 启动/精度探针失败。
- **静态依据**：BoltOPs 报告 `third_party/boltops/docs/ops/fused_moe/performance_report_qwen35_20260919.md`（同 E256/N512/K2048/topk=8 BF16 形状）；`libq4*.so` 候选为 FP16 签名，**不得**作为 BF16 回退目标。

### C06-02 GEMM 微内核路径：pk_fma 朴素 vs mmac 矩阵核探针

- **改动点**：矩阵乘内核在 `v_pk_fma`/标量 FMA 朴素路径与 DCU `v_mmac` 矩阵核（离线探针 `gemm_dumma.hip`）之间切换；主线优先复用 BoltOPs 已覆盖范围，自研 mmac 仅作候选。
- **预期收益方向**：走向矩阵核路径以提升单指令算术密度（mmac 16×16×16 = 8192 FLOP/wave，打包 FMA ≈2 FLOP/线程·lane）；**收益按动态执行步数与占用率评估，不以静态 `v_mmac` 条数考核**（见 roofline §5.0）；实际利用率受占用率/访存约束，**N/A（未实测）**。
- **风险**：`gemm_dumma` VGPR 243（占用率仅约 3 wave/SIMD，见 roofline §4）；mmac 仅 bf16/f16 一路离线打通；FP16 签名库在 BF16 模型下错配即数值错误；未做 gfx936 验收。
- **回退方式**：回退到 vllm_fl/BoltOPs GEMM 路径，停用自研 mmac 探针。
- **回退判定条件**：(a) 数值超差；(b) spill/占用率恶化或真机吞吐不升反降；(c) IR 无 mmac 调用点或运行时未走到矩阵核路径；(d) dtype 签名与 BF16 模型不匹配。
- **微内核调优方向（动态效率导向，见 §2.1）**：K 循环软件流水线、LDS 双缓冲与 load/mma 重叠、ds_read 搬移与 waitcnt 平衡、bank conflict 消除、tail 处理。

### C06-03 `gpu_memory_utilization`（只允许预算内合法取值，禁止降利用率掩盖失败）

- **改动点**：基线 0.95。合法调整方向仅限：在真机复核 KV/状态/激活峰值后，于预算允许范围内重算；**不允许**通过下调利用率来"放下"模型。
- **预期收益方向**：为 KV 池/并发留出合理显存；不承诺吞吐收益。
- **风险**：提高利用率会压缩 KV 缓存与临时张量余量；当前余量 12.573 GiB（仿真），真机未核。
- **回退方式**：回到 0.95 基线。
- **回退判定条件**：(a) 真机显存峰值超门槛或 OOM 前兆；(b) KV 块数/碎片异常；(c) 任何需要下调利用率才能启动的情况——视为缺陷，打回而不是降门槛。
- **禁止**：把降低 `gpu_memory_utilization` 作为兜底手段（见 §3 禁止静默降级清单 D1）。

### C06-04 KV cache 分页块大小（block_size）

- **改动点**：基线 16；候选 32 / 64（须与 vLLM cache 配置对齐）。
- **预期收益方向**：更大块可能降低分页/元数据开销、改善长上下文 KV 访存局部性；小块减少碎片与分配粒度。收益方向 **N/A（未实测）**。
- **风险**：大块在短序列下内部碎片上升、KV 有效容量下降；块大小改动影响分页器与前缀缓存命中。
- **回退方式**：回到 block_size=16。
- **回退判定条件**：(a) 长/短上下文 TTFT 或 decode 退化；(b) KV 有效容量下降超门禁；(c) 前缀缓存命中率显著下降。

### C06-05 `max_num_seqs` 并发度

- **改动点**：基线 128；按真机 decode 延迟与 KV 容量上调/下调。
- **预期收益方向**：吞吐随并发变化的工作点选择；单流 decode 延迟与批量吞吐权衡。**N/A（未实测）**。
- **风险**：并发过高拉长单序列 decode 与 TTFT；过低浪费批处理 GEMM 效率。
- **回退方式**：回到 128。
- **回退判定条件**：(a) P95 TTFT / decode 延迟越门禁；(b) 显存峰值越线；(c) 批内 token 凑批效率下降。
- **禁止**：用静默压低 `max_num_seqs` 来掩盖显存/性能缺陷（D2）。

### C06-06 TP2 通信与计算重叠开关

- **改动点**：RowParallel/MoE 输出 all-reduce 与专家/投影计算的流水重叠；评估 kernel/运行时交错调度（当前 eager 模式串行，无图内重叠）。
- **预期收益方向**：隐藏 PCIe 上 RCCL all-reduce 时间；收益 **N/A（未实测）**，须真机时间线确认。
- **风险**：重叠需要 kernel/运行时支持；错误重叠可能改变规约顺序或增加临时缓冲；RCCL fine-grain 映射已要求 `HSA_FORCE_FINE_GRAIN_PCIE=1`。
- **回退方式**：回到计算→all-reduce 串行基线。
- **回退判定条件**：(a) 规约求和数值不一致；(b) 通信阻塞或 hang；(c) 重叠后吞吐无改善或退化；(d) 临时缓冲显存越线。

### C06-07 MTP 开关与草案长度（draft tokens）

- **改动点**：投机解码 MTP 开/关；开启时调整草案 token 数（draft length）。
- **预期收益方向**：接受率足够时提升有效 decode tok/s；接受率低时 verify 开销反拖延迟。收益 **N/A（未实测）**。
- **风险**：verify 多候选分块寄存器压力高（`verify_multi` 最高 VGPR 256、spill 72）；草案过长放大 verify 算力与显存；接受率未知。
- **回退方式**：关闭 MTP，回到单轮 decode；草案长度回到保守值。
- **回退判定条件**：(a) 接受率低于门禁导致净吞吐下降；(b) verify 内核 spill/占用率恶化；(c) 数值/采样一致性失败；(d) 显存峰值越线。

### C06-08 GDN 递归态 dtype：FP32 → BF16（精度门禁）

- **改动点**：30 层线性注意力递归态由 FP32 降 BF16，状态占用约减半（预算 3.838 GiB 中递归态部分）。
- **预期收益方向**：降低状态带宽/显存占用；**必须先过精度验证**，收益 **N/A（未实测）**。
- **风险**：递归累积误差在长序列/多层上放大；数值漂移影响生成质量。
- **回退方式**：回到 FP32 递归态。
- **回退判定条件**：(a) 长序列输出质量/数值超差；(b) 递归态收敛异常；(c) 真机验证未通过即保持 FP32。

### C06-09 占位：enforce_eager / CUDA graph 捕获（待真机评估，默认不改）

- **改动点**：评估关闭 eager、启用 CUDA/HIP graph 捕获以降低 launch 开销；当前 `enforce_eager=True`，图池预算记 0。
- **预期收益方向**：降低小 M decode 的 launch 占比；**N/A（未实测）**。
- **风险**：图捕获占用额外显存与初始化时间；动态形状/投机 verify 可能无法入图；当前验收口径为 eager。
- **回退方式**：回到 `enforce_eager=True`。
- **回退判定条件**：(a) 图捕获失败或形状不兼容；(b) 图池显存越线；(c) 真机延迟无改善。

## 2. 候选与旋钮对照

| ID | 旋钮域 | 可独立切换 | 基线 | 主要风险 |
|---|---|---|---|---|
| C06-01 | MoE backend | 是 | vllm_fl | 形状覆盖 / 数值对齐 |
| C06-02 | GEMM 微内核 | 是 | pk_fma/朴素 | VGPR 占用 / dtype 错配 |
| C06-03 | gpu_memory_utilization | 是 | 0.95 | KV/临时余量 |
| C06-04 | KV block_size | 是 | 16 | 碎片 / 前缀缓存 |
| C06-05 | max_num_seqs | 是 | 128 | 延迟 / 吞吐权衡 |
| C06-06 | 通信-计算重叠 | 是 | 串行 | 规约一致性 / hang |
| C06-07 | MTP 开关/草案长度 | 是 | 关/保守 | 接受率 / verify 占用 |
| C06-08 | GDN 状态 dtype | 是 | FP32 | 递归误差 |
| C06-09 | eager / graph | 是（评估） | eager | 形状兼容 / 显存 |

### 2.1 GEMM 微内核调优方向（动态效率导向，对应 C06-02）

> 目标是**动态执行效率与占用率**，不是把汇编静态 `v_mmac` 条数堆高；静态条数受 llc re-roll 影响，跨内核不可比（口径见 `roofline_model.md` §5.0）。下列方向供真机 profiling 后逐项验证：

1. **K 循环软件流水线**：LDS 双缓冲，使 A/B fragment 加载与 mmac 计算在 K 步间重叠，隐藏访存延迟。
2. **ds_read 搬移与 waitcnt 平衡**：按需前移 `ds_read`，匹配 `s_waitcnt` 依赖边界，既不缺等待也不过度阻塞。
3. **bank conflict 消除**：核对 LDS 寻址映射，减少同 bank 多访问冲突；兼顾 64 KiB/CU 预算。
4. **tail 处理**：非整除 M/N/K 分片的收尾块单独路径，避免主循环补零或退化分支拖慢。
5. **寄存器/占用率整改**：与 §roofline §4.4 一致——缩 M/N tile、减流水级数、必要时 fragment 落 LDS 换 VGPR；双缓冲（方向 1）与降 VGPR（方向 5）存在取舍，须真机按 `waves_per_eu` 与实测吞吐权衡。

## 3. 禁止静默降级清单（门禁 D1–D7，供 G0–G9 脚本引用）

| 编号 | 禁止的降级手段 | 门禁检查点 |
|---|---|---|
| D1 | 自动下调 `gpu_memory_utilization` 来"放下"模型 | 启动前核对利用率与预算表一致；运行中不得自动降档；OOM/越线必须报缺陷而非降门槛 |
| D2 | 静默压低 `max_num_seqs` / `max_model_len` / 输出长度来省资源 | 记录并发、上下文、最大输出长度；偏离基线须显式标注并复测 |
| D3 | 静默切到低性能 kernel / 参考（reference）实现 | 启动后记录 MoE/GEMM backend 与 kernel 类别；参考实现兜底须显式告警（参考路径离线约慢数百倍量级，见 serve_config 注释） |
| D4 | 未经精度验证降精度（BF16→FP16/FP8/INT8，含递归态 dtype） | dtype 门禁：模型 BF16；候选库 dtype 签名匹配；任何 dtype 切换先过数值门禁 |
| D5 | 关闭专家 / 状态缓存 / PLE-Engram / MTP 来省显存 | 关闭项必须显式记录；禁止默认关闭功能模块换取启动 |
| D6 | 静默回退 CPU/参考算子路径 | 设备路径与回退路径均可观测；CPU 兜底须显式标记 |
| D7 | 以缩短上下文/截断输出掩盖 prefill 峰值或 KV 不足 | prefill 峰值、KV 块数、有效上下文长度须实测留痕 |

### 门禁检查点（供脚本引用）

1. **配置一致性**：utilization、dtype、并发、上下文、block_size、backend 与基线/候选 JSON 一致；偏离有记录。
2. **dtype 匹配**：启用的候选库内核签名与模型 BF16 匹配；FP16 签名库禁止在 BF16 模型启用。
3. **显存门禁**：真机峰值 ≤ 门槛 60.781 GiB；余量按预算表复核，不靠降利用率达标。
4. **backend 留痕**：记录实际 MoE/GEMM backend、kernel 类别（mmac/mfma/FlagGems/Triton/参考）、指令类别计数。
5. **精度门禁**：atol/rtol 超差比例在允许范围；MTP 采样一致性通过。
6. **功能完整性**：专家、状态、PLE、MTP 启用状态显式可见，无静默关闭。

## 4. 与性能目标的对应（规划，非承诺）

> 三档目标为 **规划映射**，不是吞吐承诺；最终以真机实测为准。下列"必须命中"指达到该档所依赖的候选方向，不代表单独启用即达标。

| 档位 | Decode 目标 | 必须命中的候选 | 前提说明 |
|---|---|---|---|
| 底线 | **≥ 5.5 tok/s** | C06-01（非参考 MoE backend）、C06-02（非朴素 pk_fma 矩阵路径）、C06-05 基线并发、C06-07 MTP 关或保守草案 | 先保证不在参考实现/朴素 FMA 路径；精度与显存门禁通过 |
| 争一 | **≥ 10 tok/s** | 底线全部 + C06-06 通信计算重叠、C06-04 KV 块调优、C06-07 MTP 开启且草案长度经实测 | 重叠与 MTP 收益须真机时间线/接受率确认 |
| 挑战 | **≥ 15 tok/s** | 争一全部 + C06-08 状态 dtype 验证通过、C06-02 占用率整改（VGPR 降至 ≤128/≤64，见 roofline §4.4）、C06-09 graph 评估通过 | 依赖矩阵核占用率、状态带宽与 launch 开销同时改善；缺口最大，风险最高 |

## 5. 必须真机实测的判据（当前全部 N/A）

| 判据 | 口径 | 现状 |
|---|---|---|
| Decode 吞吐 | 单流与并发下 tok/s（P50） | **N/A（未实测）** |
| TTFT | P50 / P95（ms） | **N/A（未实测）** |
| Prefill 吞吐 | tokens/s（批内 prefill） | **N/A（未实测）** |
| 显存峰值 | GiB/卡（含权重/KV/状态/激活/工作区） | **N/A（未实测）** |

> 以上四项在真机 profiling 前不得填写估算值；Roofline 仅给解析上限与瓶颈归类，不替代实测。
