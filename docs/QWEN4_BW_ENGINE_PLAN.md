# Qwen4-BW 高性能推理执行引擎——完整技术规划（2026-12-13）

> 项目定位升级：从「Qwen4 海光适配」→「面向海光 BW 的专用 AI 推理执行引擎研发」。
> 核心原则：**数学模型寻找方向，生产代码实现，真实硬件裁决。**
> 继承 R01–R11 与全部历史成果，不另开冲突分支。

## 一、项目现状锁定（证据截至 2026-12-12）

### CPU 侧研发（已完成）
| 项 | 状态 | 证据 |
|---|---|---|
| R01–R11 数学建模与求解体系 | ✅ | DAG/Roofline/DES/CP-SAT/Z3/Hypothesis/Optuna 全交付 |
| MoE/GEMV/GDN/HC 生产内核 | ✅ CPU 验证+接线 | 差分/Z3/Hypothesis；真机 dispatch 部分实证 |
| Graph v3 Custom Op + ModelRunner 接线 | ✅ | torch.ops.q4 注册验证 |
| 全模型调用链 | ✅ 9/9（+SSE 协议） | full_model_callchain_check |
| 故障注入 | ✅ 12 项 | fault_injection_tests |
| Hypothesis | ✅ 4 组×2 万例 | htest_new_kernels |
| GDN 长序列 | ✅ 8192 token eps=0.0028 | long_sequence_regression |
| 部署漂移 | ✅ drift=0 | deployment_drift_audit |
| R10 HC GEMV 故障根因 | ✅ 定位 | 调用方参数错误（N'=32768≠W N=5120）|

### 真机验收（未完成——硬验收）
| 项 | 状态 |
|---|---|
| 17 项准入 | 8 通过；Worker 加载/显存/带宽/峰值/capture/MTP 接受率/性能 待完成 |
| serve 一次启动 | ❌ **三次尝试三个断点**（Engram UVA→CUTLASS warmup→EngineCore spawn 挂起） |
| 真实性能 | ❌ **无数据**（S1-S5 全为 PREDICTED：121.96/179.77/201.43/202.55）|

### 性能口径纠正（本规划撤回）
- **1.281 tok/s 撤回**（无充分证据作可比基线）
- vLLM 1.70 为端到端数据且 decode 指标计算错误；Transformers 5.19 为另一套环境——**不可直接比较**
- **第一件事：建立统一真机基线**（阶段 G0）

## 二、整体技术架构

```
OpenAI API / vLLM 服务层          ← 请求/Tokenization/流式/会话（vLLM 保留）
Qwen4 Decode Dispatcher            ← 按 Batch/Context/Shape/MTP/硬件状态选执行计划
静态高性能路径                      ← Graph v3 + 固定地址参数缓冲 + 融合 Kernel
通用回退路径                        ← 原始 vLLM 执行机制（三层守卫：能力检测/调用守卫/原路径回退）
海光 GPU 专项执行层
  MoE Engine（BF16 专家/间接索引/Grouped GEMM）
  GDN Engine（Conv+Scan+状态）
  Decode GEMV（M=1 专用/零拷贝）
  QSA Engine（Attention/Indexer）
  HC Engine（融合残差归一化）
  MTP Engine（草稿+验证）
双卡运行时与资源管理               ← TP2/RCCL/HBM/KV Cache/PLE/显存池/HIP Graph
```

**三个关键设计决策**：
1. **不重写整个 vLLM**——vLLM 负责服务；独立构建 Qwen4 专用 Dispatcher+GPU 执行路径
2. **高性能路径不破坏原始路径**——每个算子具备能力检测/守卫/回退（已实现：Q4_*_FUSED 开关+守卫注入 12 项）
3. **数学建模独立于运行时**——NetworkX/OR-Tools/SimPy/Z3/SALib/Optuna 离线研究，不进生产请求路径

## 三、R01–R11 职责与优先级（重新明确）

| 专项 | 技术路线 | 核心问题 | 新优先级 |
|---|---|---|---|
| R01 | 分层 DAG | L0 算子级串行 ≠ L1-L3 无并行空间（四层建模继续） | **P1** |
| R02 | Roofline | HBM/LDS/计算实际瓶颈 | P1 |
| R03 | HIP Graph | 消主机提交开销（需真机 capture） | P2 |
| R04 | Kernel Fusion | 减 Launch/HBM 中间张量 | **P1 主攻** |
| R05 | Persistent Kernel | T=1 无收益——保留研究不作主攻 | P5 |
| R06 | BF16 MoE | Top-8 紧凑访问/零拷贝/间接索引（**单 token 复用率=1，不押注复用**） | P2 |
| R07 | RCCL | AllReduce 在关键路径，普通重叠收益零——暂缓盲目优化 | P5 |
| R08 | 显存生命周期 | KV/PLE/临时/Graph Pool | P2 |
| R09 | 自适应 MTP | **先测真实接受率再算综合成本**（不预设 k=4） | P3 |
| R10 | 联合寻优 | 架构×算子×资源 Pareto | P3 |
| R11 | 形式化验证 | 约束/反例/正确性 | 贯穿 |

**优先级主线**：降单 token 执行成本（P1：融合+DAG 四层）→ Graph+capture（P2）→ MoE/GEMV 权重访问（P2）→ MTP 按实测（P3）→ Persistent/RCCL 按数据（P5）。

## 四、三级性能目标（统一口径后）

| 级 | 目标 | 用途 | 验收 |
|---|---|---|---|
| **正式交付** | **100+ tok/s** | 单用户 BF16 TP2 完整模型真机 | 必须达到 |
| **中间攻坚** | **150–180** | 融合+Dispatcher+Graph 快路径突破 | 判断架构收益 |
| **挑战** | **200+** | 执行架构联合优化+MTP 实测净收益 | 研究挑战非承诺 |

候选预测（PREDiCTED，非成绩）：S1 121.96→G1 首次验收 / S2 179.77→G2 / S3 201.43→G3 / S4 202.55→MTP 验证。
**不牺牲 100 的确定性换 200——先可交付引擎再提升。**

## 五、研发阶段（G0–G4）

| 阶段 | 内容 | 出口 |
|---|---|---|
| **G0 真机基线** | 双卡/gfx936/DTK/ABI 核实；BF16 完整加载；0.92 显存/KV/PLE/峰值；原始路径真实 Decode；算子耗时/HBM/Launch/RCCL 采集 | 第一份可信真机性能报告 |
| **G1 100+ 交付** | HC/GDN/MoE/GEMV 快路径接入；数值差分+回退；Dispatcher 命中实证；BF16 TP2 decode | 真实 ≥100 tok/s |
| **G2 150–180 攻坚** | Graph v3 真机 capture；固定地址参数缓冲；GPU 提交优化；GDN/MoE/HC 融合深化；双 Rank 同步+Pool | 150–180 区间 |
| **G3 200 挑战** | Tile 级并行+资源约束调度；权重读取/HBM 优化；GPU 原生调度研究；MTP 按实测接受率；多目标重寻优 | >200 tok/s |
| **G4 产品化** | 2K/8K/32K 上下文；长跑+重启；OOM/恢复/双卡一致；多请求与单请求分评；OpenAI 兼容 | 可部署可回退引擎 |

## 六、统一真机性能验收口径（强制）

| 项目 | 标准 |
|---|---|
| 模型 | Qwen4-35B-A3B 完整 |
| 精度 | BF16 |
| 并行 | TP2（两卡同一请求，**禁乘二**） |
| 并发 | 单请求 Batch 1 |
| 主上下文 | 2K（扩展 8K/32K） |
| 输出 | ≥512 token |
| 指标 | Decode tok/s（**与端到端分开**）+ TTFT/TPOT/p50/p95/p99 |
| 重复 | ≥3 次取中位数 |
| 显存 | 0.92 初始候选 |
| 正确性 | BF16 数值验收 |
| 附加 | 自定义 Kernel 实际命中实证；MTP 开关分测；禁降精度/删计算 |

## 七、数学建模体系演进（新一代闭环）

```
真实硬件性能数据 → 更新 DAG/Roofline/DES 模型 → OR-Tools/Z3 求解
→ Agent 自主设计新架构+Kernel → 离线编译+正确性+仿真 → 真机 Benchmark → 反馈下一轮
```

**每个优化方案必须回答五问**：①数学上为何更快 ②资源是否允许 ③语义是否保持 ④调用链是否真用 ⑤真机是否获益。五项无证据不得宣布成功。

## 八、项目定位与锁定目标

**Qwen4-BW 高性能推理执行引擎（Qwen4-BW Inference Engine）**——交付：
- 海光 BW 专用 Decode 执行架构
- BF16 高性能算子与编译产物
- 自动数学建模/求解/仿真/寻优系统
- 可回退可验证 Dispatcher
- OpenAI 兼容推理服务

| 维度 | 锁定 |
|---|---|
| 硬件 | 海光 BW1000 双卡 gfx936 |
| 模型 | Qwen4-35B-A3B |
| 精度 | 完整 BF16 |
| 并行 | TP2 |
| 正式性能 | 100+ tok/s |
| 中间 | 150–180 |
| 挑战 | 200+ |
| 显存 | 0.92 |
| 服务 | OpenAI API |
| 质量 | 数学/数值/编译/调用链/真机五重验收 |

**最重要的执行调整**：CPU 侧体系已完整（边际价值低）——**真机验证优先，按实测瓶颈决定架构改造**。
